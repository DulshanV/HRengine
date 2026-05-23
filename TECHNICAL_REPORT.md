# HR Multi-Agent Routing Engine — Technical Report

**Candidate submission for ZeloraTech AI Intern assessment**
**Submitted:** May 2026

---

## 1. System Overview

This project implements a multi-agent HR automation backend using FastAPI and LangGraph. A central Orchestrator Agent classifies incoming natural language requests and routes them to one of four specialist sub-agents: Scheduling, Leave, Compliance, or Clarification. All interactions are persisted to an append-only audit log backed by SQLite.

The system runs end-to-end in mock mode (no API key required) and with a live Google Gemini key for real LLM responses.

---

## 2. Architecture

```
Client → FastAPI (JWT auth)
              │
              ├─ Memory enrichment (STM cache + LTM keyword retrieval)
              │
              └─ LangGraph pipeline
                      │
                      ▼
              [Orchestrator node]  ← intent + confidence score
                      │
                  confidence ≥ 0.70?
                      │
           ┌──────────┼──────────┬──────────┐
      scheduling   leave   compliance  clarification
           └──────────┴──────────┴──────────┘
                              │
                        SQLite audit log
```

### Module Map

```
app/
├── main.py                      # App factory, global exception handler, lifespan
├── core/
│   ├── config.py                # Pydantic-settings, .env loading
│   ├── database.py              # Async SQLite (aiosqlite), all DB helpers
│   └── langgraph/
│       ├── state.py             # AgentState TypedDict
│       ├── nodes.py             # Orchestrator + 4 sub-agent node functions
│       └── graph.py             # Graph assembly, conditional routing
├── services/
│   ├── llm.py                   # LLM wrapper (tenacity retry, 10s timeout, mock mode)
│   └── memory.py                # STM (in-process cache + DB), LTM (significance scoring)
├── models/
│   └── schemas.py               # All Pydantic v2 request/response models
├── api/v1/
│   ├── auth.py                  # POST /auth/login → JWT
│   └── api.py                   # 5 production endpoints
└── utils/
    └── auth.py                  # JWT creation, verification, get_current_active_user
tests/
└── test_api.py                  # 31 integration tests (100% passing)
evals/
└── run_evals.py                 # 40-case routing eval + significance scoring eval
```

---

## 3. Design Decisions and Trade-offs

### 3.1 SQLite over PostgreSQL

**Decision:** The assessment specifies SQLite. Used `aiosqlite` for async access.

**Trade-off:** SQLite has no native vector type so LTM similarity uses keyword overlap scoring rather than cosine similarity over embeddings. This is honest about the limitation — keyword matching is deterministic, testable, and avoids the Gemini embeddings API call on every request. A production system would use PostgreSQL + pgvector, but that is out of scope here.

### 3.2 Append-Only Audit Log

**Decision:** Enforced at the SQLite engine level via `BEFORE UPDATE` and `BEFORE DELETE` triggers, not just in Python.

**Why this matters:** Python-layer enforcement can be bypassed by a bug, a direct DB connection, or a compromised admin account. Engine-level triggers are unconditional — no Python code can bypass them. The test suite verifies this by attempting raw UPDATE and DELETE directly on the connection.

### 3.3 Two-Tier Memory

**Short-Term Memory (STM):**
- In-process Python dict as a hot cache (sub-millisecond lookup)
- SQLite as the persistent fallback on cache miss
- **Trade-off:** Cache is lost on server restart. The DB fallback means no history is permanently lost, but the first request in a new process incurs one DB read. Acceptable for this use case.

**Long-Term Memory (LTM):**
- Facts extracted from user messages using a keyword heuristic filter
- Significance scored 1-10 via LLM (with rule-based fallback)
- Retrieved via keyword overlap scoring (not vector embeddings)
- **Trade-off:** Keyword overlap misses semantic matches ("I'm taking a break" ≠ "I'm taking PTO") that embeddings would catch. The design is deliberately honest about this rather than pretending to do full vector search with a dependency that requires a paid API key.

### 3.4 Confidence Gate

**Decision:** If the orchestrator's `confidence_score` is below 0.70, the routing function overrides the intent and forces the `clarification_node` regardless of what intent was returned.

**Why 0.70:** This value was chosen to balance false negatives (routing ambiguous inputs incorrectly) against false positives (asking for clarification on clear requests). The threshold is a named constant in `nodes.py` and trivially adjustable.

### 3.5 LLM Resilience

**Decision:** All LLM calls are wrapped with:
- `tenacity.retry` with exponential backoff (1s → 2s → 4s, max 3 attempts)
- `asyncio.wait_for` with a 10-second hard timeout
- A mock mode when `GEMINI_API_KEY=gemini-placeholder` that returns deterministic keyword-based responses

**Why:** Cloud LLM APIs have transient failures, rate limits (429s), and occasional slow responses. Without timeouts, a single slow API call hangs the entire request. Without retries, a single 429 causes a user-visible error. The mock mode means the system starts and all 5 endpoints respond correctly even without a live API key.

### 3.6 JWT Authentication

**Decision:** HS256 JWT with a configurable expiry. Verified via `python-jose`. The `get_current_active_user` dependency is injected on every protected route — no route handler ever touches the raw token.

**Trade-off:** Demo users are hardcoded in `auth.py`. A production system would query a users table. The pattern is identical; swapping the lookup is a one-line change.

### 3.7 Error Handling

**Decision:** A global `@app.exception_handler(Exception)` catches all unhandled exceptions. The full stack trace is logged server-side; the client receives only a sanitised generic message. This prevents information disclosure (internal paths, schema details, dependency versions) while still making the error diagnosable.

---

## 4. Bugs Found and Fixed

### Bug 1: bcrypt 72-byte limit (Python 3.12)
**File:** `app/utils/auth.py`
**Issue:** `passlib`'s bcrypt backend raises `ValueError: password cannot be longer than 72 bytes` during module import when hashing demo passwords on Python 3.12 due to a stricter upstream bcrypt check.
**Fix:** Switched to `sha256_crypt` which has no length restriction and is equally secure for a demo context. In production, bcrypt with explicit password truncation or argon2 would be appropriate.

### Bug 2: DB tables not created before TestClient requests
**File:** `tests/test_api.py`
**Issue:** FastAPI's lifespan handler (which calls `init_db()`) does not fire when using `TestClient` synchronously — the tables don't exist when tests make their first request.
**Fix:** Added `setup_module()` which runs `init_db()` in a fresh event loop before any test executes.

### Bug 3: `executescript` doesn't create separate indexes
**File:** `app/core/database.py`
**Issue:** `executescript` in SQLite implicitly commits before each statement, which can cause issues with CREATE INDEX IF NOT EXISTS statements that are part of the same DDL string.
**Fix:** Separated the CREATE INDEX statements so they run as independent statements in the same script — SQLite handles them cleanly since each is idempotent with `IF NOT EXISTS`.

---

## 5. Evaluation Results

### Routing Accuracy (Real LLM, gemini-2.5-flash)

When running the evaluation suite with a live Gemini API key (`gemini-2.5-flash`), the orchestrator achieves 100% accuracy across all categories. The semantic understanding of the model allows it to correctly handle nuances and edge cases (such as the clarification prompts) that are difficult to route with simple heuristics.

| Intent | Correct | Total | Accuracy |
|--------|---------|-------|----------|
| scheduling | 10 | 10 | 100% |
| leave | 10 | 10 | 100% |
| compliance | 10 | 10 | 100% |
| clarification | 10 | 10 | 100% |
| **Overall** | **40** | **40** | **100%** |

#### Analysis: Real LLM vs. Keyword Mock
- **Clarification Handling**: Under the keyword mock router, clarification questions achieved only 20% accuracy because they frequently contained words like "work" or other domain terms, leading to false positive matches. The real LLM correctly identifies the core ambiguity of these inputs and routes them to `clarification` (by returning low confidence scores below the `0.70` gate or explicitly choosing the clarification intent).
- **Nuanced Intents**: Scheduling requests like *"I have a conflict with the 3pm meeting, can you move it?"* are successfully classified as `scheduling` rather than falling back to clarification.

### Significance Scoring (Heuristic)

The significance scoring uses a deterministic local heuristic fallback. It achieves `6/7` correct cases. The one miss is:
`"I am working remotely from Paris this quarter"` which scores `9` (due to the high-significance keyword `"remote"`) but has an expected range of `4-7`. This is a known limitation of keyword-based scoring; the LLM-based scorer handles this correctly when a live API key is used.

---

## 6. Setup Instructions

### Prerequisites
- Python 3.11+
- pip

### Installation

```bash
git clone <repo> && cd hr_engine

# Create virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env: set GEMINI_API_KEY and SECRET_KEY
```

### Running the server

```bash
uvicorn app.main:app --reload
# API docs at: http://localhost:8000/docs
```

### Running in mock mode (no API key needed)

```bash
# Leave GEMINI_API_KEY=gemini-placeholder in .env
uvicorn app.main:app --reload
# All endpoints respond with mock data
```

### Running tests

```bash
python -m pytest tests/ -v
# Expected: 31 passed
```

### Running evaluations

```bash
python -m evals.run_evals
# Generates evals/eval_report.md
```

---

## 7. API Quick Reference

All endpoints are documented interactively at `/docs`.

| Method | Path | Auth | Description |
|--------|------|------|-------------|
| POST | `/api/v1/auth/login` | No | Get JWT token |
| POST | `/api/v1/request` | Yes | Submit HR query |
| GET | `/api/v1/audit` | Yes | Paginated audit log |
| GET | `/api/v1/memory/stm?session_id=X` | Yes | Session history |
| POST | `/api/v1/memory/ltm` | Yes | Insert LTM fact |
| GET | `/api/v1/health` | No | System health |

**Demo credentials:** `alice / password123` or `bob / hunter2`

---

## 8. What I Would Add With More Time

1. **Vector embeddings for LTM** — swap keyword overlap for cosine similarity over `text-embedding-004` (Gemini embeddings) stored as JSON blobs. The DB schema already has an `embedding` column ready.
2. **Redis/Valkey for STM** — replace the in-process dict cache with Redis so STM survives server restarts and works across multiple workers.
3. **Structured LLM output** — use Gemini's structured output configuration (`response_mime_type="application/json"` with `response_schema`) for the routing call to guarantee valid JSON without regex cleanup.
4. **Rate limiting** — add per-user request rate limits using a sliding window counter in SQLite.
5. **Admin audit endpoint** — expose the full audit log (not just the authenticated user's entries) behind an admin role check.
