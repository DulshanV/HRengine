"""
app/services/llm.py
───────────────────
Thin wrapper around the Google Gemini API.

Resilience features
───────────────────
• tenacity retry: exponential backoff, max 3 attempts, catches transient errors.
• asyncio.wait_for timeout: any single inference step is hard-capped at 10 s.
• If the LLM key is not set (GEMINI_API_KEY=gemini-placeholder) every call returns
  a sensible mock response so the server still starts and endpoints respond.
"""

import asyncio
import json
import logging
import re
from typing import Any

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.core.config import get_settings

logger = logging.getLogger(__name__)

_MOCK_MODE_SENTINEL = "gemini-placeholder"

# ── Mock responses ─────────────────────────────────────────────────────────────
# Returned when GEMINI_API_KEY is not configured — lets the server run locally
# without spending money.

_MOCK_ROUTING_RESPONSE = json.dumps(
    {"intent": "scheduling", "confidence_score": 0.88, "reasoning": "Mock: keyword 'schedule' detected"}
)

_MOCK_AGENT_RESPONSE = (
    "This is a mock response. Configure GEMINI_API_KEY in your .env file "
    "to receive real LLM responses."
)

_MOCK_JSON_RESPONSE: dict[str, Any] = {"score": 5, "reason": "Mock significance score"}


# ── LLM client ────────────────────────────────────────────────────────────────


def _get_client():
    """Lazy-import google-genai and return a Client."""
    try:
        from google import genai
        return genai.Client(api_key=get_settings().gemini_api_key)
    except ImportError as exc:
        raise RuntimeError("google-genai package not installed") from exc


def _is_mock_mode() -> bool:
    return get_settings().gemini_api_key == _MOCK_MODE_SENTINEL


# ── Core call with retry + timeout ────────────────────────────────────────────


@retry(
    retry=retry_if_exception_type(Exception),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    stop=stop_after_attempt(3),
    reraise=True,
)
async def _call_with_retry(
    contents: list[dict],
    model: str,
    system_prompt: str | None = None,
    temperature: float = 0.2,
) -> str:
    """
    Internal: one generate_content call, wrapped in tenacity.

    The decorator retries up to 3× with exponential back-off (1 s → 2 s → 4 s).
    Transient network errors and rate-limit 429s are both retried.
    """
    from google.genai import types

    client = _get_client()
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=temperature,
    )
    response = await client.aio.models.generate_content(
        model=model,
        contents=contents,
        config=config,
    )
    return response.text or ""


async def call_llm(
    system_prompt: str,
    user_message: str,
    history: list[dict] | None = None,
    temperature: float = 0.2,
) -> str:
    """
    High-level chat completion with a 10-second hard timeout.

    Parameters
    ----------
    system_prompt : str
        The agent persona / instruction block.
    user_message : str
        The user's current input.
    history : list[dict] | None
        Prior turns in standard message format (role/content pairs).
    temperature : float
        Sampling temperature; low for classification, higher for generation.

    Returns
    -------
    str
        The model's reply text, or a mock string in dev mode.
    """
    if _is_mock_mode():
        logger.debug("LLM mock mode active — returning canned response")
        return _MOCK_AGENT_RESPONSE

    # Convert roles and structure contents for Gemini
    contents = []
    if history:
        for msg in history:
            role = "model" if msg.get("role") == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": msg.get("content", "")}]})
    contents.append({"role": "user", "parts": [{"text": user_message}]})

    try:
        content = await asyncio.wait_for(
            _call_with_retry(
                contents=contents,
                model=get_settings().llm_model,
                system_prompt=system_prompt,
                temperature=temperature,
            ),
            timeout=10.0,
        )
        return content
    except asyncio.TimeoutError:
        logger.error("LLM call timed out after 10 s")
        raise RuntimeError("LLM inference timed out. Please retry.")


async def call_llm_json(prompt: str) -> dict[str, Any]:
    """
    Call the LLM expecting a JSON response.

    Strips markdown code fences before parsing so the model doesn't have to
    be perfect. Returns _MOCK_JSON_RESPONSE in mock mode.
    """
    if _is_mock_mode():
        return _MOCK_JSON_RESPONSE

    raw = await call_llm(
        system_prompt="You are a JSON-only responder. Output valid JSON and nothing else.",
        user_message=prompt,
        temperature=0.0,
    )
    # Strip ```json ... ``` wrappers the model sometimes adds
    cleaned = re.sub(r"^```(?:json)?\s*", "", raw.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)


async def call_llm_routing(user_message: str, ltm_context: str) -> str:
    """
    Specialised call for the intent-classification orchestrator.

    Returns raw string expected to be valid JSON matching RoutingDecision schema.
    """
    if _is_mock_mode():
        # In mock mode, do simple keyword routing for demo purposes
        lower = user_message.lower()
        if any(w in lower for w in ["schedule", "meeting", "calendar", "appointment", "time"]):
            intent, conf = "scheduling", 0.91
        elif any(w in lower for w in ["leave", "vacation", "pto", "sick", "holiday", "off"]):
            intent, conf = "leave", 0.93
        elif any(w in lower for w in ["policy", "compliance", "rule", "regulation", "code", "conduct"]):
            intent, conf = "compliance", 0.87
        else:
            intent, conf = "clarification", 0.45
        return json.dumps(
            {"intent": intent, "confidence_score": conf, "reasoning": f"Mock: keyword match for '{intent}'"}
        )

    system_prompt = (
        "You are an HR request router. Classify the employee's message into exactly one intent.\n\n"
        "Intents:\n"
        "  scheduling  — meeting, calendar, shift, appointment requests\n"
        "  leave       — PTO, sick leave, FMLA, holiday, absence\n"
        "  compliance  — policy questions, code of conduct, legal HR matters\n"
        "  clarification — ambiguous; you cannot confidently assign the above\n\n"
        "Return ONLY valid JSON: "
        '{"intent": "<one of the four>", "confidence_score": <0.0-1.0>, "reasoning": "<one sentence>"}\n\n'
        + (f"Employee profile context:\n{ltm_context}\n" if ltm_context else "")
    )
    raw = await call_llm(
        system_prompt=system_prompt,
        user_message=user_message,
        temperature=0.0,
    )
    cleaned = re.sub(r"^```(?:json)?\s*", "", raw.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned
