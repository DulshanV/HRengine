"""
app/core/langgraph/graph.py
───────────────────────────
Assembles the LangGraph StateGraph and compiles it into a runnable.

Graph topology
──────────────
    START
      │
      ▼
  orchestrator_node          ← classifies intent + confidence
      │
      ▼
  [conditional_route]        ← confidence < 0.70 → clarification
      ├─ scheduling  → scheduling_node
      ├─ leave       → leave_node
      ├─ compliance  → compliance_node
      └─ clarification → clarification_node
                │
                ▼
              END

The compiled graph is cached at module level so it is built once at startup
and reused for every request (LangGraph compilation is not cheap).
"""

import logging
from functools import lru_cache

from langgraph.graph import END, START, StateGraph

from app.core.langgraph.nodes import (
    CONFIDENCE_THRESHOLD,
    clarification_node,
    compliance_node,
    leave_node,
    orchestrator_node,
    scheduling_node,
)
from app.core.langgraph.state import AgentState

logger = logging.getLogger(__name__)


# ── Routing function ──────────────────────────────────────────────────────────

def _route_by_intent(state: AgentState) -> str:
    """
    Conditional edge function: returns the name of the next node.

    Confidence gate: if the orchestrator is not sufficiently sure,
    override the intent and route to clarification regardless.
    """
    confidence = state.get("confidence_score", 0.0)
    intent = state.get("intent", "clarification")

    if confidence < CONFIDENCE_THRESHOLD:
        logger.info(
            "Low confidence (%.2f < %.2f) — forcing clarification node", confidence, CONFIDENCE_THRESHOLD
        )
        return "clarification_node"

    node_map = {
        "scheduling": "scheduling_node",
        "leave": "leave_node",
        "compliance": "compliance_node",
        "clarification": "clarification_node",
    }
    return node_map.get(intent, "clarification_node")


# ── Graph builder ─────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def build_graph():
    """
    Build and compile the HR routing graph.

    lru_cache ensures this runs once per interpreter lifetime.
    The compiled graph is thread-safe and can be shared across async tasks.
    """
    graph = StateGraph(AgentState)

    # Register nodes
    graph.add_node("orchestrator_node", orchestrator_node)
    graph.add_node("scheduling_node", scheduling_node)
    graph.add_node("leave_node", leave_node)
    graph.add_node("compliance_node", compliance_node)
    graph.add_node("clarification_node", clarification_node)

    # Entry point
    graph.add_edge(START, "orchestrator_node")

    # Conditional routing after orchestrator
    graph.add_conditional_edges(
        "orchestrator_node",
        _route_by_intent,
        {
            "scheduling_node": "scheduling_node",
            "leave_node": "leave_node",
            "compliance_node": "compliance_node",
            "clarification_node": "clarification_node",
        },
    )

    # All sub-agents terminate the graph
    graph.add_edge("scheduling_node", END)
    graph.add_edge("leave_node", END)
    graph.add_edge("compliance_node", END)
    graph.add_edge("clarification_node", END)

    compiled = graph.compile()
    logger.info("LangGraph HR routing graph compiled successfully")
    return compiled


async def run_graph(initial_state: AgentState) -> AgentState:
    """
    Execute the compiled graph with the given initial state.

    Returns the final AgentState after all nodes have executed.
    Raises RuntimeError on graph execution failures (caller handles this).
    """
    graph = build_graph()
    result = await graph.ainvoke(initial_state)
    return result
