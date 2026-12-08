"""End-to-end tests covering full multi-step Anchor workflows via Python HTTP SDK and Engine."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from anchor.api.app import create_app
from anchor.core.config import PipelineConfig
from anchor.generate.providers import StaticTestProvider
from anchor.sdk.client import AsyncAnchorClient
from anchor.security.auth import AuthManager


@pytest.mark.e2e
async def test_e2e_async_python_sdk_against_fastapi_asgi(tmp_path: Path) -> None:
    cfg = PipelineConfig()
    cfg.store.backend = "embedded"
    cfg.store.data_dir = str(tmp_path / "e2e_data")
    auth = AuthManager(api_keys_raw="sdk-key:acme:dev1:eng", allow_anonymous=False)

    llm_calls = 0

    def mock_llm(messages: list[dict[str, str]], **kwargs: object) -> str:
        nonlocal llm_calls
        llm_calls += 1
        return "Graceful drain timeout is 30s before generation swap [Document 1]."

    provider = StaticTestProvider(name="local-test", policy="local", handler=mock_llm)
    app = create_app(config=cfg, auth_manager=auth, providers=[provider])

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://anchor.local") as raw_http:
            sdk = AsyncAnchorClient(
                base_url="http://anchor.local",
                api_key="sdk-key",
                http_client=raw_http,
            )
            ing = await sdk.ingest_text(
                collection_id="eng-kb",
                display_name="Runbook.md",
                text="Restart worker pool with graceful drain timeout 30s before generation swap.",
                visibility="public",
            )
            assert ing["chunks_written"] >= 1

            ans1 = await sdk.answer(
                query="What is the worker drain timeout?",
                collection_id="eng-kb",
            )
            assert "30s" in ans1["answer"]
            assert ans1["cache_hit"] is False
            assert ans1["extractive_fallback"] is False
            assert llm_calls == 1

            # Second identical query hits scoped semantic cache without invoking LLM again!
            ans2 = await sdk.answer(
                query="What is the worker drain timeout?",
                collection_id="eng-kb",
            )
            assert ans2["cache_hit"] is True
            assert ans2["lane"] == "cache"
            assert llm_calls == 1
