"""
app/main.py
───────────
FastAPI application factory.

Key responsibilities
────────────────────
• Lifespan handler: initialises the SQLite database and pre-compiles the
  LangGraph on startup so the first request isn't slow.
• Global exception handler: catches any unhandled exception and returns a
  sanitised HTTP 500 — raw Python tracebacks are never exposed to clients.
• Router registration: mounts the auth and core API routers under /api/v1.
• CORS: permissive in dev, should be locked down for production deployment.
"""

import logging
import traceback
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.v1 import api as core_router
from app.api.v1 import auth as auth_router
from app.core.config import get_settings
from app.core.database import init_db
from app.core.langgraph.graph import build_graph

settings = get_settings()

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── Lifespan ───────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Run startup tasks before serving requests, cleanup on shutdown."""
    logger.info("Starting HR Routing Engine…")
    await init_db()
    build_graph()          # Pre-compile LangGraph (cached by lru_cache)
    logger.info("Startup complete — server ready")
    yield
    logger.info("Shutting down HR Routing Engine")


# ── Application factory ────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    app = FastAPI(
        title="HR Multi-Agent Routing Engine",
        description=(
            "A LangGraph-powered HR automation platform that routes employee "
            "natural language requests to specialist sub-agents with full "
            "audit logging and two-tier memory."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # ── CORS ───────────────────────────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],   # Tighten to specific origins in production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Global exception handler ───────────────────────────────────────────────
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        """
        Catch-all handler: logs the full traceback server-side and returns a
        sanitised message to the client.

        This ensures that internal details (DB schema, file paths, stack frames)
        are never leaked to end users while still being fully visible in logs.
        """
        logger.error(
            "Unhandled exception on %s %s\n%s",
            request.method,
            request.url.path,
            traceback.format_exc(),
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "detail": (
                    "An unexpected operational issue occurred. "
                    "Our support teams have been notified. "
                    "Please phrase your request differently or retry later."
                )
            },
        )

    # ── Routers ────────────────────────────────────────────────────────────────
    app.include_router(auth_router.router, prefix="/api/v1")
    app.include_router(core_router.router, prefix="/api/v1")

    return app


app = create_app()
