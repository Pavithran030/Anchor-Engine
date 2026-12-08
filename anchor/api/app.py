"""FastAPI application factory with lifespan warm-up, security headers, CORS, and Admin Console."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from anchor.api.routes import admin_router, health_router, v1_router
from anchor.core.config import PipelineConfig, load_anchor_env
from anchor.core.interfaces import LLMProvider
from anchor.sdk.engine import AnchorEngine
from anchor.security.auth import AuthManager
from anchor.security.headers import SecurityHeadersMiddleware

_PACKAGED_CONSOLE_DIR = Path(__file__).resolve().parent.parent / "_console"
_REPO_CONSOLE_DIR = Path(__file__).resolve().parent.parent.parent / "console"
_CONSOLE_DIR = (
    _PACKAGED_CONSOLE_DIR
    if (_PACKAGED_CONSOLE_DIR / "index.html").exists()
    else _REPO_CONSOLE_DIR
)


def create_app(
    *,
    config: PipelineConfig | None = None,
    engine: AnchorEngine | None = None,
    auth_manager: AuthManager | None = None,
    providers: list[LLMProvider] | None = None,
    max_body_size: int = 32 * 1024 * 1024,
) -> FastAPI:
    """Create configured FastAPI application for Anchor RAG."""
    load_anchor_env()
    active_engine = engine or AnchorEngine(
        config=config, auth_manager=auth_manager, providers=providers
    )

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
        version="0.1.0",
        description="Standalone, drop-in hybrid RAG engine with adaptive CRAG control and ACL-in-query security.",
        lifespan=lifespan,
        max_body_size=max_body_size,
    )
    application.state.engine = active_engine

    application.add_middleware(SecurityHeadersMiddleware)
    cors_origins = list(active_engine.config.security.cors_origins)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-API-Key", "X-Admin-Key", "X-Tenant-Id", "X-User-Id", "X-Roles"],
    )

    application.include_router(health_router)
    application.include_router(v1_router)
    application.include_router(admin_router)

    if _CONSOLE_DIR.exists() and (_CONSOLE_DIR / "index.html").exists():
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


app: FastAPI = _default_app()
