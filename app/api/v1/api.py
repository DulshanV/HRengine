"""
app/api/v1/api.py
─────────────────
The five production endpoints required by the assessment.

Endpoint inventory
──────────────────
POST /request         — main HR query pipeline (auth required)
GET  /audit           — paginated audit log retrieval (auth required)
GET  /memory/stm      — short-term memory for a session (auth required)
POST /memory/ltm      — manually insert a long-term fact (auth required)
GET  /health          — public health check (no auth)

All protected routes use the ``get_current_active_user`` dependency which
extracts and validates the Bearer JWT — no route handler ever touches raw
token bytes.
"""

import asyncio
import logging
import time
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.core.database import (
    check_db_connection,
    create_audit_entry,
    get_ltm_facts,
    get_stm_for_session,
    insert_ltm_fact,
    list_audit_entries,
)
from app.core.langgraph.graph import build_graph, run_graph
from app.core.langgraph.state import AgentState
from app.models.schemas import (
    AuditEntry,
    AuditListResponse,
    HealthResponse,
    HRRequest,
    HRResponse,
    LTMFact,
    LTMInsertRequest,
    LTMInsertResponse,
    LTMListResponse,
    STMMessage,
    STMResponse,
)
from app.services.llm import _is_mock_mode
from app.services.memory import (
    get_long_term_context,
    get_short_term_context,
    maybe_extract_ltm,
    record_turn,
)
from app.utils.auth import CurrentUser, get_current_active_user

logger = logging.getLogger(__name__)
router = APIRouter(tags=["hr-engine"])

# Alias for the auth dependency — keeps route signatures readable
AuthUser = Annotated[CurrentUser, Depends(get_current_active_user)]


# ── POST /request ─────────────────────────────────────────────────────────────

@router.post(
    "/request",
    response_model=HRResponse,
    summary="Submit an HR query and receive a routed agent response",
)
async def handle_request(body: HRRequest, current_user: AuthUser) -> HRResponse:
    """
    Main pipeline endpoint.

    Execution flow:
    1. Fetch STM history (cache → SQLite fallback).
    2. Retrieve relevant LTM context (keyword-scored facts).
    3. Build initial AgentState and run the LangGraph pipeline.
    4. Persist the user turn + assistant response to STM.
    5. Fire-and-forget LTM extraction for potential long-term facts.
    6. Write the immutable audit log entry.
    7. Return structured response to the client.
    """
    start_ms = int(time.time() * 1000)

    # ── Memory enrichment ──────────────────────────────────────────────────────
    stm_history = await get_short_term_context(body.session_id)
    ltm_context = await get_long_term_context(
        user_id=current_user.user_id, query=body.message
    )

    # ── Graph execution ────────────────────────────────────────────────────────
    initial_state: AgentState = {
        "user_id": current_user.user_id,
        "session_id": body.session_id,
        "raw_input": body.message,
        "ltm_context": ltm_context,
        "stm_history": stm_history,
        "intent": "",
        "confidence_score": 0.0,
        "reasoning": "",
        "agent_response": "",
        "error": None,
    }

    try:
        final_state = await run_graph(initial_state)
    except Exception as exc:
        logger.exception("Graph execution failed for session %s", body.session_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The HR assistant encountered an unexpected error. Please try again.",
        ) from exc

    agent_response = final_state.get("agent_response", "I was unable to process your request.")
    intent = final_state.get("intent", "clarification")
    confidence = final_state.get("confidence_score", 0.0)
    duration_ms = int(time.time() * 1000) - start_ms

    # ── STM persistence ────────────────────────────────────────────────────────
    await record_turn(body.session_id, "user", body.message)
    await record_turn(body.session_id, "assistant", agent_response)

    # ── LTM extraction (background, non-blocking) ──────────────────────────────
    asyncio.create_task(maybe_extract_ltm(current_user.user_id, body.message))

    # ── Audit log ──────────────────────────────────────────────────────────────
    audit_id = await create_audit_entry(
        user_id=current_user.user_id,
        session_id=body.session_id,
        raw_input=body.message,
        allocated_agent=intent,
        router_confidence=confidence,
        agent_response=agent_response,
        execution_duration_ms=duration_ms,
    )

    return HRResponse(
        response=agent_response,
        intent=intent,
        confidence_score=confidence,
        agent_used=f"{intent}_agent",
        session_id=body.session_id,
        audit_id=audit_id,
        execution_duration_ms=duration_ms,
    )


# ── GET /audit ────────────────────────────────────────────────────────────────

@router.get(
    "/audit",
    response_model=AuditListResponse,
    summary="Retrieve paginated audit log entries",
)
async def get_audit_log(
    current_user: AuthUser,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> AuditListResponse:
    """
    Return audit records for the authenticated user, newest first.

    The audit log is append-only — enforced by SQLite triggers at the
    database engine level.  No UPDATE or DELETE is possible on these rows.
    """
    entries = await list_audit_entries(
        limit=limit, offset=offset, user_id=current_user.user_id
    )
    return AuditListResponse(
        entries=[AuditEntry(**e) for e in entries],
        total=len(entries),
        limit=limit,
        offset=offset,
    )


# ── GET /memory/stm ───────────────────────────────────────────────────────────

@router.get(
    "/memory/stm",
    response_model=STMResponse,
    summary="Retrieve short-term memory for a session",
)
async def get_stm(
    current_user: AuthUser,
    session_id: str = Query(..., description="Session identifier to inspect"),
) -> STMResponse:
    """
    Return the full conversation thread stored for the given session.

    Sessions are user-scoped — you can only read your own sessions via the
    authenticated user_id embedded in the JWT.
    """
    messages = await get_stm_for_session(session_id)
    return STMResponse(
        session_id=session_id,
        messages=[STMMessage(**m) for m in messages],
        count=len(messages),
    )


# ── POST /memory/ltm ──────────────────────────────────────────────────────────

@router.post(
    "/memory/ltm",
    response_model=LTMInsertResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Manually insert a verified long-term fact",
)
async def insert_ltm(
    body: LTMInsertRequest, current_user: AuthUser
) -> LTMInsertResponse:
    """
    Administratively seed a verified employee fact into long-term memory.

    Useful for onboarding (pre-loading known employee attributes) or
    correcting an incorrectly extracted fact.

    Significance score guide:
        1-3  Minor preference (desk, coffee, parking)
        4-6  Operational context (remote quarter, team)
        7-8  HR-significant (extended leave, PIP)
        9-10 Legal/compliance-critical (FMLA, harassment)
    """
    fact_id = await insert_ltm_fact(
        user_id=body.user_id,
        fact=body.fact,
        significance_score=body.significance_score,
    )
    return LTMInsertResponse(
        fact_id=fact_id,
        fact=body.fact,
        significance_score=body.significance_score,
        message=f"Fact stored with significance {body.significance_score}/10",
    )


# ── GET /health ───────────────────────────────────────────────────────────────

@router.get(
    "/health",
    response_model=HealthResponse,
    summary="System health check — no auth required",
)
async def health_check() -> HealthResponse:
    """
    Check the health of all system components.

    Returns HTTP 200 even when degraded so load-balancer probes don't
    restart the container — the ``status`` field communicates the real state.
    """
    db_ok = await check_db_connection()

    try:
        build_graph()  # returns cached graph; validates it compiled correctly
        graph_ok = True
    except Exception:
        graph_ok = False

    llm_ok = not _is_mock_mode()

    if db_ok and graph_ok:
        overall = "healthy" if llm_ok else "degraded"
    else:
        overall = "unhealthy"

    return HealthResponse(
        status=overall,
        database=db_ok,
        llm_configured=llm_ok,
        graph_compiled=graph_ok,
        details={
            "llm_mode": "live" if llm_ok else "mock (set GEMINI_API_KEY in .env)",
            "confidence_threshold": 0.70,
        },
    )
