"""
app/core/langgraph/nodes.py
───────────────────────────
One async function per graph node.  Each function receives the full AgentState,
does its work, and returns a dict of fields to merge back into the state.

Node inventory
──────────────
• orchestrator_node   — classifies intent, sets confidence_score
• scheduling_node     — handles calendar / shift / meeting requests
• leave_node          — handles PTO, FMLA, absence requests
• compliance_node     — handles policy and code-of-conduct questions
• clarification_node  — asks the user to clarify when confidence < 0.70

Every sub-agent follows the same pattern:
  1. Build a role-specific system prompt.
  2. Inject STM history and LTM context.
  3. Call the LLM (with tenacity retry via call_llm).
  4. Return {"agent_response": <text>}.
"""

import json
import logging

from app.core.langgraph.state import AgentState
from app.services.llm import call_llm, call_llm_routing

logger = logging.getLogger(__name__)

# ── Confidence threshold ───────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.70


# ── Helper: format STM for the prompt ─────────────────────────────────────────

def _format_stm(history: list[dict]) -> str:
    if not history:
        return ""
    lines = [f"{m['role'].upper()}: {m['content']}" for m in history]
    return "[Recent conversation]\n" + "\n".join(lines)


# ── Orchestrator node ──────────────────────────────────────────────────────────

async def orchestrator_node(state: AgentState) -> dict:
    """
    Classify the employee's message and set routing fields.

    Calls call_llm_routing which returns JSON matching:
        {"intent": str, "confidence_score": float, "reasoning": str}

    On any parse failure the intent falls back to 'clarification' with
    confidence 0.0 so the graph always has a valid routing decision.
    """
    logger.info("Orchestrator processing input for session %s", state["session_id"])

    try:
        raw = await call_llm_routing(
            user_message=state["raw_input"],
            ltm_context=state.get("ltm_context", ""),
        )
        parsed = json.loads(raw)
        intent = parsed.get("intent", "clarification")
        confidence = float(parsed.get("confidence_score", 0.0))
        reasoning = parsed.get("reasoning", "")

        # Validate intent is one of our four known values
        valid_intents = {"scheduling", "leave", "compliance", "clarification"}
        if intent not in valid_intents:
            logger.warning("Unknown intent '%s' returned by router; defaulting to clarification", intent)
            intent = "clarification"
            confidence = 0.0

    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        logger.error("Orchestrator failed to parse routing response: %s", exc)
        intent = "clarification"
        confidence = 0.0
        reasoning = "Could not parse router response"

    logger.info("Routed to '%s' with confidence=%.2f", intent, confidence)
    return {
        "intent": intent,
        "confidence_score": confidence,
        "reasoning": reasoning,
    }


# ── Sub-agent nodes ────────────────────────────────────────────────────────────

async def scheduling_node(state: AgentState) -> dict:
    """
    Handle scheduling, calendar, shift, and appointment requests.

    In a production system this node would integrate with a calendar API.
    For the assessment it returns a well-formed stub response that demonstrates
    the pattern without a live integration dependency.
    """
    system_prompt = (
        "You are ScheduleBot, an expert HR scheduling assistant. "
        "Help employees with meeting scheduling, shift management, calendar bookings, "
        "and appointment coordination. Be specific and action-oriented. "
        "If you need more information, ask one clarifying question.\n\n"
        + _format_stm(state.get("stm_history", []))
        + ("\n\n" + state["ltm_context"] if state.get("ltm_context") else "")
    )
    response = await call_llm(
        system_prompt=system_prompt,
        user_message=state["raw_input"],
        temperature=0.3,
    )
    return {"agent_response": response}


async def leave_node(state: AgentState) -> dict:
    """
    Handle PTO requests, sick leave, FMLA, holiday booking, and absence queries.
    """
    system_prompt = (
        "You are LeaveBot, an expert HR leave management assistant. "
        "Help employees with PTO requests, sick leave, FMLA, parental leave, "
        "holiday entitlements, and absence reporting. "
        "Always confirm the dates and type of leave being requested. "
        "Remind the employee to get line-manager approval where required.\n\n"
        + _format_stm(state.get("stm_history", []))
        + ("\n\n" + state["ltm_context"] if state.get("ltm_context") else "")
    )
    response = await call_llm(
        system_prompt=system_prompt,
        user_message=state["raw_input"],
        temperature=0.3,
    )
    return {"agent_response": response}


async def compliance_node(state: AgentState) -> dict:
    """
    Handle HR policy questions, code-of-conduct queries, and compliance matters.
    """
    system_prompt = (
        "You are ComplianceBot, an expert HR compliance and policy assistant. "
        "Help employees understand HR policies, codes of conduct, workplace regulations, "
        "and compliance requirements. "
        "Always cite that employees should consult the official policy document or HR "
        "department for formal guidance — your responses are informational only.\n\n"
        + _format_stm(state.get("stm_history", []))
        + ("\n\n" + state["ltm_context"] if state.get("ltm_context") else "")
    )
    response = await call_llm(
        system_prompt=system_prompt,
        user_message=state["raw_input"],
        temperature=0.2,
    )
    return {"agent_response": response}


async def clarification_node(state: AgentState) -> dict:
    """
    Fallback node for low-confidence or ambiguous requests.

    Does NOT execute any operational tools — purely asks the user to clarify.
    This is the safety net that prevents a misrouted request from accidentally
    triggering a leave submission or compliance action on ambiguous input.
    """
    logger.info(
        "Clarification node reached (confidence=%.2f, reasoning=%s)",
        state.get("confidence_score", 0.0),
        state.get("reasoning", ""),
    )
    system_prompt = (
        "You are an HR assistant. The employee's request was unclear or too ambiguous "
        "to route to a specialist. Ask ONE clear, friendly clarifying question to help "
        "understand whether they need help with: scheduling, leave, or HR policy/compliance. "
        "Do not make any assumptions or take any actions yet.\n\n"
        + _format_stm(state.get("stm_history", []))
    )
    response = await call_llm(
        system_prompt=system_prompt,
        user_message=state["raw_input"],
        temperature=0.4,
    )
    return {"agent_response": response}
