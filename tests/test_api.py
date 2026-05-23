"""
tests/test_api.py
─────────────────
Integration test suite for the HR Routing Engine.

All tests run against an in-process FastAPI TestClient backed by a temp SQLite
database.  The DB is initialised synchronously in setup_module() before any
test runs — this is the correct pattern when the lifespan event loop doesn't
fire under TestClient.
"""

import asyncio
import os
import re
import tempfile

import pytest
from fastapi.testclient import TestClient

# ── Environment setup MUST precede any app import ──────────────────────────────
_tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
os.environ["SQLITE_DB_PATH"] = _tmp.name
os.environ["SECRET_KEY"] = "test-secret-key-32-chars-minimum!!"
os.environ["GEMINI_API_KEY"] = "gemini-placeholder"

from app.main import app  # noqa: E402
from app.core.database import init_db  # noqa: E402

client = TestClient(app, raise_server_exceptions=False)


def setup_module(module):
    """Initialise the DB before any test in this module runs."""
    loop = asyncio.new_event_loop()
    loop.run_until_complete(init_db())
    loop.close()


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def alice_token() -> str:
    resp = client.post("/api/v1/auth/login", json={"username": "alice", "password": "password123"})
    assert resp.status_code == 200, resp.text
    return resp.json()["access_token"]


@pytest.fixture(scope="module")
def auth_headers(alice_token) -> dict:
    return {"Authorization": f"Bearer {alice_token}"}


# ── Auth ───────────────────────────────────────────────────────────────────────

class TestAuth:
    def test_login_success(self):
        resp = client.post("/api/v1/auth/login", json={"username": "alice", "password": "password123"})
        assert resp.status_code == 200
        body = resp.json()
        assert "access_token" in body
        assert body["token_type"] == "bearer"
        assert body["user_id"] == "usr_alice"

    def test_login_wrong_password(self):
        resp = client.post("/api/v1/auth/login", json={"username": "alice", "password": "wrong"})
        assert resp.status_code == 401

    def test_login_unknown_user(self):
        resp = client.post("/api/v1/auth/login", json={"username": "nobody", "password": "x"})
        assert resp.status_code == 401

    def test_protected_route_without_token(self):
        resp = client.get("/api/v1/audit")
        # FastAPI HTTPBearer returns 403 when no Authorization header is present
        assert resp.status_code in (401, 403)


# ── Health ─────────────────────────────────────────────────────────────────────

class TestHealth:
    def test_health_returns_200(self):
        assert client.get("/api/v1/health").status_code == 200

    def test_health_structure(self):
        body = client.get("/api/v1/health").json()
        for field in ("status", "database", "llm_configured", "graph_compiled"):
            assert field in body

    def test_health_db_connected(self):
        assert client.get("/api/v1/health").json()["database"] is True

    def test_health_graph_compiled(self):
        assert client.get("/api/v1/health").json()["graph_compiled"] is True

    def test_health_mock_mode_degraded(self):
        body = client.get("/api/v1/health").json()
        assert body["status"] in ("healthy", "degraded")
        assert body["llm_configured"] is False


# ── POST /request ──────────────────────────────────────────────────────────────

class TestRequestEndpoint:
    def test_basic_request_returns_200(self, auth_headers):
        resp = client.post(
            "/api/v1/request",
            json={"message": "I need to schedule a meeting", "session_id": "sess-1"},
            headers=auth_headers,
        )
        assert resp.status_code == 200, resp.text

    def test_response_has_required_fields(self, auth_headers):
        body = client.post(
            "/api/v1/request",
            json={"message": "schedule a team standup", "session_id": "sess-2"},
            headers=auth_headers,
        ).json()
        for field in ("response", "intent", "confidence_score", "agent_used", "audit_id", "execution_duration_ms"):
            assert field in body

    def test_scheduling_intent(self, auth_headers):
        body = client.post(
            "/api/v1/request",
            json={"message": "I want to schedule a meeting next Monday", "session_id": "sess-sched"},
            headers=auth_headers,
        ).json()
        assert body["intent"] == "scheduling"
        assert body["confidence_score"] >= 0.70

    def test_leave_intent(self, auth_headers):
        body = client.post(
            "/api/v1/request",
            json={"message": "I need to request sick leave for tomorrow", "session_id": "sess-leave"},
            headers=auth_headers,
        ).json()
        assert body["intent"] == "leave"

    def test_compliance_intent(self, auth_headers):
        body = client.post(
            "/api/v1/request",
            json={"message": "What is the company policy on remote work?", "session_id": "sess-comp"},
            headers=auth_headers,
        ).json()
        assert body["intent"] == "compliance"

    def test_ambiguous_routes_to_clarification(self, auth_headers):
        body = client.post(
            "/api/v1/request",
            json={"message": "I want to adjust things because of last Friday", "session_id": "sess-amb"},
            headers=auth_headers,
        ).json()
        assert body["intent"] == "clarification"

    def test_audit_id_is_uuid(self, auth_headers):
        body = client.post(
            "/api/v1/request",
            json={"message": "book a meeting room", "session_id": "sess-uuid"},
            headers=auth_headers,
        ).json()
        uuid_re = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
        assert uuid_re.match(body["audit_id"]), f"Not a UUID: {body['audit_id']}"

    def test_request_requires_auth(self):
        resp = client.post("/api/v1/request", json={"message": "hello", "session_id": "x"})
        assert resp.status_code in (401, 403)

    def test_empty_message_rejected(self, auth_headers):
        resp = client.post("/api/v1/request", json={"message": "", "session_id": "x"}, headers=auth_headers)
        assert resp.status_code == 422


# ── GET /audit ────────────────────────────────────────────────────────────────

class TestAuditEndpoint:
    def test_audit_returns_list(self, auth_headers):
        client.post("/api/v1/request",
            json={"message": "schedule something", "session_id": "audit-sess"},
            headers=auth_headers)
        resp = client.get("/api/v1/audit", headers=auth_headers)
        assert resp.status_code == 200
        body = resp.json()
        assert "entries" in body
        assert isinstance(body["entries"], list)

    def test_audit_entry_required_fields(self, auth_headers):
        client.post("/api/v1/request",
            json={"message": "I need leave", "session_id": "audit-fields"},
            headers=auth_headers)
        entries = client.get("/api/v1/audit", headers=auth_headers).json()["entries"]
        assert len(entries) > 0
        for field in ("id", "timestamp", "user_id", "session_id", "raw_input",
                      "allocated_agent", "router_confidence", "agent_response",
                      "execution_duration_ms"):
            assert field in entries[0], f"Missing audit field: {field}"

    def test_audit_pagination(self, auth_headers):
        resp = client.get("/api/v1/audit?limit=2&offset=0", headers=auth_headers)
        assert resp.status_code == 200
        assert resp.json()["limit"] == 2


# ── GET /memory/stm ───────────────────────────────────────────────────────────

class TestSTMEndpoint:
    def test_stm_populated_after_request(self, auth_headers):
        session_id = "stm-populated"
        client.post("/api/v1/request",
            json={"message": "book a room for Monday", "session_id": session_id},
            headers=auth_headers)
        resp = client.get(f"/api/v1/memory/stm?session_id={session_id}", headers=auth_headers)
        assert resp.status_code == 200
        body = resp.json()
        assert body["session_id"] == session_id
        assert body["count"] >= 2  # user + assistant

    def test_stm_empty_session(self, auth_headers):
        resp = client.get("/api/v1/memory/stm?session_id=never-existed-xyz", headers=auth_headers)
        assert resp.status_code == 200
        assert resp.json()["count"] == 0


# ── POST /memory/ltm ──────────────────────────────────────────────────────────

class TestLTMEndpoint:
    def test_insert_ltm_fact(self, auth_headers):
        resp = client.post("/api/v1/memory/ltm",
            json={"user_id": "usr_alice", "fact": "Alice is working remotely from Berlin", "significance_score": 6},
            headers=auth_headers)
        assert resp.status_code == 201
        body = resp.json()
        assert "fact_id" in body
        assert body["significance_score"] == 6

    def test_score_zero_rejected(self, auth_headers):
        resp = client.post("/api/v1/memory/ltm",
            json={"user_id": "usr_alice", "fact": "test", "significance_score": 0},
            headers=auth_headers)
        assert resp.status_code == 422

    def test_score_eleven_rejected(self, auth_headers):
        resp = client.post("/api/v1/memory/ltm",
            json={"user_id": "usr_alice", "fact": "test", "significance_score": 11},
            headers=auth_headers)
        assert resp.status_code == 422


# ── Significance scoring ──────────────────────────────────────────────────────

class TestSignificanceScoring:
    def test_fmla_scores_high(self):
        from app.services.memory import _heuristic_significance
        assert _heuristic_significance("I am requesting FMLA parental leave") >= 8

    def test_coffee_scores_low(self):
        from app.services.memory import _heuristic_significance
        assert _heuristic_significance("I prefer the coffee on floor 2") <= 3

    def test_moderate_fact_mid_range(self):
        from app.services.memory import _heuristic_significance
        score = _heuristic_significance("I transferred to the engineering team")
        assert 3 <= score <= 7


# ── Append-only audit enforcement ────────────────────────────────────────────

class TestAppendOnlyAudit:
    def test_update_blocked_by_trigger(self):
        """DB-level trigger must block UPDATE on audit_log."""
        import aiosqlite
        from app.core.config import get_settings

        async def _try():
            async with aiosqlite.connect(get_settings().sqlite_db_path) as conn:
                try:
                    await conn.execute("UPDATE audit_log SET raw_input='hacked' WHERE 1=1")
                    await conn.commit()
                    return False
                except Exception:
                    return True

        result = asyncio.new_event_loop().run_until_complete(_try())
        assert result, "audit_log UPDATE trigger did not fire"

    def test_delete_blocked_by_trigger(self):
        """DB-level trigger must block DELETE on audit_log."""
        import aiosqlite
        from app.core.config import get_settings

        async def _try():
            async with aiosqlite.connect(get_settings().sqlite_db_path) as conn:
                try:
                    await conn.execute("DELETE FROM audit_log WHERE 1=1")
                    await conn.commit()
                    return False
                except Exception:
                    return True

        result = asyncio.new_event_loop().run_until_complete(_try())
        assert result, "audit_log DELETE trigger did not fire"
