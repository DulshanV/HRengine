"""
app/core/langgraph/state.py
───────────────────────────
Shared state schema passed through every node in the LangGraph pipeline.

Using TypedDict keeps the state plain-serialisable (no Pydantic overhead at
every graph transition) while still giving type-checker coverage.
"""

from typing import Any, TypedDict


class AgentState(TypedDict):
    """
    Mutable bag of state threaded through the LangGraph execution.

    Fields are populated incrementally as the graph executes:
        orchestrator_node  → fills intent, confidence_score, reasoning
        memory enrichment  → fills ltm_context, stm_history
        sub-agent node     → fills agent_response
    """

    # ── Input ──────────────────────────────────────────────────────────────────
    user_id: str
    session_id: str
    raw_input: str

    # ── Memory context (injected before agent call) ────────────────────────────
    ltm_context: str           # formatted LTM block or empty string
    stm_history: list[dict]    # last N turns for the prompt

    # ── Routing decision (set by orchestrator node) ────────────────────────────
    intent: str                # scheduling | leave | compliance | clarification
    confidence_score: float    # 0.0 – 1.0
    reasoning: str             # one-sentence explanation from the router

    # ── Final output (set by sub-agent node) ──────────────────────────────────
    agent_response: str

    # ── Metadata ───────────────────────────────────────────────────────────────
    error: str | None          # populated if a node raises a handled exception
