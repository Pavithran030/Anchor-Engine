"""FastAPI application factory with lifespan warm-up, security headers, CORS, rate limits, and console."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from anchor import __version__
from anchor.api.routes import admin_router, health_router, v1_router
from anchor.core.config import PipelineConfig, load_anchor_env
from anchor.core.interfaces import LLMProvider
from anchor.sdk.engine import AnchorEngine
from anchor.security.auth import AuthManager
from anchor.security.headers import SecurityHeadersMiddleware
from anchor.security.ratelimit import RateLimitMiddleware, TokenBucketLimiter

_CONSOLE_DIR = Path(__file__).resolve().parent.parent / "_console"


def create_app(
    *,
    config: PipelineConfig | None = None,
    engine: AnchorEngine | None = None,
    auth_manager: AuthManager | None = None,
    providers: list[LLMProvider] | None = None,
    max_body_size: int | None = None,
    serve_console: bool = True,
) -> FastAPI:
    """Create configured FastAPI application for Anchor RAG.

    Authentication fails closed: unless API keys / a JWT secret are configured, requests are
    rejected, except when anonymous local-development access is explicitly enabled
    (``AuthManager(allow_anonymous=True)``, ``ANCHOR_ALLOW_ANONYMOUS=1``, or ``anchor serve`` on a
    loopback address).
    """
    load_anchor_env()
    active_engine = engine or AnchorEngine(
        config=config, auth_manager=auth_manager, providers=providers
    )
    cfg = active_engine.config
    body_limit = max_body_size or (cfg.ingestion.max_file_bytes + 1024 * 1024)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        await active_engine.initialize(warmup=True)
        app_instance.state.engine = active_engine
        try:
            yield
        finally:
            await active_engine.close()

    application = FastAPI(
        title="Anchor RAG Engine",
        version=__version__,
        description=(
            "Standalone, drop-in hybrid RAG engine with adaptive CRAG control and "
            "ACL-in-query security."
        ),
        lifespan=lifespan,
        max_body_size=body_limit,
    )
    application.state.engine = active_engine

    application.add_middleware(SecurityHeadersMiddleware)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.security.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "X-API-Key",
            "X-Admin-Key",
            "X-Tenant-Id",
            "X-User-Id",
            "X-Roles",
        ],
    )
    if cfg.security.rate_limit.enabled:
        application.add_middleware(
            RateLimitMiddleware,
            limiter=TokenBucketLimiter(
                rate_per_minute=cfg.security.rate_limit.requests_per_minute,
                burst=cfg.security.rate_limit.burst,
            ),
        )

    application.include_router(health_router)
    application.include_router(v1_router)
    application.include_router(admin_router)

    if serve_console and (_CONSOLE_DIR / "index.html").exists():
        application.frontend("/", directory=str(_CONSOLE_DIR))

    return application


def _default_app() -> FastAPI:
    load_anchor_env()
    cfg_path = Path("pipeline.yaml")
    cfg = None
    if cfg_path.exists():
        from anchor.core.config import load_pipeline_config

        cfg = load_pipeline_config(cfg_path)
    return create_app(config=cfg)


_DEFAULT_APP: FastAPI | None = None


def __getattr__(name: str) -> Any:
    """Build the module-level ``app`` lazily (for ``uvicorn anchor.api.app:app``).

    Importing this module no longer constructs an engine, reads ``pipeline.yaml``, or touches the
    data directory as a side effect.
    """
    global _DEFAULT_APP
    if name == "app":
        if _DEFAULT_APP is None:
            _DEFAULT_APP = _default_app()
        return _DEFAULT_APP
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
