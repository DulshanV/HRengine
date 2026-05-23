"""
app/models/schemas.py
─────────────────────
Pydantic v2 models for API request validation and response serialisation.

Keeping all schemas in one file makes it easy to audit the public API surface
and ensures consistent field naming across endpoints.
"""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


# ── Auth ───────────────────────────────────────────────────────────────────────

class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user_id: str


# ── /request endpoint ──────────────────────────────────────────────────────────

class HRRequest(BaseModel):
    """Inbound HR query from an employee."""
    message: str = Field(..., min_length=1, max_length=2000, description="Employee's natural language query")
    session_id: str = Field(..., min_length=1, max_length=64, description="Client-managed session identifier")


class RoutingDecision(BaseModel):
    """Structured output from the orchestrator — enforced by Pydantic at the API boundary."""
    intent: Literal["scheduling", "leave", "compliance", "clarification"]
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    reasoning: str


class HRResponse(BaseModel):
    """Full response returned to the client after graph execution."""
    response: str
    intent: str
    confidence_score: float
    agent_used: str
    session_id: str
    audit_id: str
    execution_duration_ms: int


# ── /audit endpoint ────────────────────────────────────────────────────────────

class AuditEntry(BaseModel):
    id: str
    timestamp: str
    user_id: str
    session_id: str
    raw_input: str
    allocated_agent: str
    router_confidence: float
    agent_response: str
    execution_duration_ms: int


class AuditListResponse(BaseModel):
    entries: list[AuditEntry]
    total: int
    limit: int
    offset: int


# ── /memory/stm endpoint ───────────────────────────────────────────────────────

class STMMessage(BaseModel):
    id: str
    session_id: str
    role: str
    content: str
    timestamp: str


class STMResponse(BaseModel):
    session_id: str
    messages: list[STMMessage]
    count: int


# ── /memory/ltm endpoint ───────────────────────────────────────────────────────

class LTMInsertRequest(BaseModel):
    """Manually insert a verified fact into a user's long-term memory."""
    user_id: str = Field(..., description="Target user ID")
    fact: str = Field(..., min_length=1, max_length=1000)
    significance_score: int = Field(
        ...,
        ge=1,
        le=10,
        description="1=minor preference, 10=legal/compliance-critical",
    )

    @field_validator("significance_score")
    @classmethod
    def clamp_score(cls, v: int) -> int:
        return max(1, min(10, v))


class LTMInsertResponse(BaseModel):
    fact_id: str
    fact: str
    significance_score: int
    message: str


class LTMFact(BaseModel):
    id: str
    user_id: str
    fact: str
    significance_score: int
    created_at: str


class LTMListResponse(BaseModel):
    user_id: str
    facts: list[LTMFact]
    count: int


# ── /health endpoint ───────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: Literal["healthy", "degraded", "unhealthy"]
    database: bool
    llm_configured: bool
    graph_compiled: bool
    details: dict[str, Any] = Field(default_factory=dict)
