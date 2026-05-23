"""
app/services/memory.py
──────────────────────
Two-tier memory system.

Short-Term Memory (STM)
───────────────────────
• An in-process dict acts as the hot cache (O(1) lookup).
• On cache miss the last 5 turns are loaded from SQLite and cached.
• Every new message is written to both the cache and the DB.
• Trade-off: the in-process cache is lost on server restart; the SQLite
  fallback ensures persistence across restarts.

Long-Term Memory (LTM)
───────────────────────
• Facts extracted from conversations are stored with a significance score (1-10).
• Significance is calculated by prompting the LLM with structured output.
  If the LLM is unavailable we fall back to a rule-based heuristic so the
  system degrades gracefully rather than crashing.
• Retrieval uses keyword-overlap scoring (no embedding dependency) which is
  honest about the trade-off in the technical report.
"""

import asyncio
import logging
from typing import Any

from app.core.database import (
    append_stm_message,
    get_ltm_facts,
    get_stm_history,
    insert_ltm_fact,
)

logger = logging.getLogger(__name__)

# ── STM hot cache ─────────────────────────────────────────────────────────────
# session_id → list of {"role": str, "content": str, "timestamp": str}
_stm_cache: dict[str, list[dict[str, Any]]] = {}

STM_WINDOW = 5  # number of recent turns injected into the prompt


async def get_short_term_context(session_id: str) -> list[dict[str, Any]]:
    """
    Return the last STM_WINDOW messages for a session.

    Checks the in-process cache first; falls back to SQLite on a miss.
    """
    if session_id in _stm_cache:
        return _stm_cache[session_id][-STM_WINDOW:]

    # Cache miss — hydrate from persistent store
    history = await get_stm_history(session_id=session_id, limit=STM_WINDOW)
    _stm_cache[session_id] = history
    logger.debug("STM cache miss for session %s; loaded %d turns", session_id, len(history))
    return history


async def record_turn(session_id: str, role: str, content: str) -> None:
    """Persist a conversation turn to both the cache and SQLite."""
    entry = {"role": role, "content": content}

    # Update in-process cache
    if session_id not in _stm_cache:
        _stm_cache[session_id] = []
    _stm_cache[session_id].append(entry)

    # Persist asynchronously (don't block the response)
    await append_stm_message(session_id=session_id, role=role, content=content)


# ── LTM significance scoring ──────────────────────────────────────────────────

# Heuristic keyword sets used as a lightweight fallback when the LLM is unavailable.
_HIGH_SIGNIFICANCE_KEYWORDS = {
    "fmla", "maternity", "paternity", "harassment", "discrimination",
    "termination", "resignation", "medical", "disability", "legal",
    "complaint", "grievance", "investigation", "remote", "relocation",
}
_LOW_SIGNIFICANCE_KEYWORDS = {
    "coffee", "desk", "parking", "lunch", "printer", "wifi",
    "temperature", "noise", "chair",
}


def _heuristic_significance(fact: str) -> int:
    """
    Rule-based significance scorer used when the LLM call is unavailable.

    Returns a score in [1, 10] based on keyword presence.
    This is intentionally simple — see the technical report for trade-offs.
    """
    lower = fact.lower()
    if any(kw in lower for kw in _HIGH_SIGNIFICANCE_KEYWORDS):
        return 9
    if any(kw in lower for kw in _LOW_SIGNIFICANCE_KEYWORDS):
        return 2
    # Moderate default for factual personal statements
    return 5


async def calculate_fact_significance(fact: str) -> int:
    """
    Grade the corporate/legal/operational importance of a fact on 1-10.

    Attempts an LLM call with structured output; falls back to the heuristic
    scorer if the LLM is unavailable or returns an invalid value.

    Scale reference:
        1-3  Logistical preference (desk location, coffee preference)
        4-6  Operational context (remote work quarter, team transfers)
        7-8  HR-significant (extended leave, performance plans)
        9-10 Legal/compliance-critical (FMLA, harassment reports)
    """
    try:
        from app.services.llm import call_llm_json

        prompt = (
            "You are an HR data classifier. Rate the corporate, legal, and operational "
            "significance of the following employee fact on a scale from 1 to 10.\n\n"
            "Scale:\n"
            "1-3: Minor logistical preference (desk location, coffee order)\n"
            "4-6: Operational context (remote work, team transfer)\n"
            "7-8: HR-significant (extended leave, performance improvement plan)\n"
            "9-10: Legal/compliance-critical (FMLA, harassment, disability accommodation)\n\n"
            f'Fact: "{fact}"\n\n'
            'Respond with ONLY a JSON object: {"score": <integer 1-10>, "reason": "<brief reason>"}'
        )
        result = await call_llm_json(prompt)
        score = int(result.get("score", 5))
        return max(1, min(10, score))
    except Exception as exc:
        logger.warning("LLM significance scoring failed (%s); using heuristic", exc)
        return _heuristic_significance(fact)


# ── LTM extraction pipeline ───────────────────────────────────────────────────

_EXTRACTABLE_PATTERNS = [
    "i am", "i'm", "i will", "i'll", "my ", "i work", "i live",
    "i'm based", "i'm located", "i need", "i have",
]


def _looks_like_personal_fact(text: str) -> bool:
    """Quick filter: does this text contain a personal declaration?"""
    lower = text.lower()
    return any(pattern in lower for pattern in _EXTRACTABLE_PATTERNS)


async def maybe_extract_ltm(user_id: str, user_message: str) -> None:
    """
    Background task: if the message looks like a personal fact, score and store it.

    Designed to be called with asyncio.create_task() so it doesn't delay the
    main response pipeline.
    """
    if not _looks_like_personal_fact(user_message):
        return

    try:
        score = await calculate_fact_significance(user_message)
        if score >= 4:  # Only persist operationally meaningful facts
            await insert_ltm_fact(
                user_id=user_id,
                fact=user_message,
                significance_score=score,
            )
            logger.info(
                "LTM fact stored for user %s (score=%d): %.60s…", user_id, score, user_message
            )
    except Exception as exc:
        # Never let LTM extraction crash the main request
        logger.error("LTM extraction failed: %s", exc)


async def get_long_term_context(user_id: str, query: str) -> str:
    """
    Retrieve relevant LTM facts and format them as a context block for prompt injection.

    Returns an empty string if no facts are stored yet.
    """
    facts = await get_ltm_facts(user_id=user_id, query=query, top_k=5)
    if not facts:
        return ""

    lines = [f"- [{f['significance_score']}/10] {f['fact']}" for f in facts]
    return "[Employee Profile Context — injected from long-term memory]\n" + "\n".join(lines)
