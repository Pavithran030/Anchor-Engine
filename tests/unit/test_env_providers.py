"""Unit tests for .env loading and automatic Gemini / Groq provider selection."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from anchor.core.config import PipelineConfig, load_anchor_env
from anchor.core.errors import ProviderError
from anchor.core.models import ACL, DocumentInput
from anchor.generate.providers import (
    GeminiProvider,
    GroqProvider,
    auto_discover_providers,
)
from anchor.retrieve.embedders import GeminiEmbedder, build_embedder
from anchor.sdk.engine import AnchorEngine


@pytest.mark.unit
def test_load_anchor_env_reads_dotenv_without_overriding_explicit_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ANCHOR_DISABLE_DOTENV", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "explicit-os-groq-key")

    env_file = tmp_path / ".env"
    env_file.write_text(
        "GEMINI_API_KEY=dotenv-gemini-key\nGROQ_API_KEY=dotenv-groq-key\n",
        encoding="utf-8",
    )

    loaded = load_anchor_env(env_path=env_file, force=True)
    assert loaded is True
    assert __import__("os").environ.get("GEMINI_API_KEY") == "dotenv-gemini-key"
    # Explicit OS env var must win over .env
    assert __import__("os").environ.get("GROQ_API_KEY") == "explicit-os-groq-key"


@pytest.mark.unit
def test_auto_discover_providers_selects_based_on_env_availability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "ANCHOR_PROVIDER_PREFERENCE"):
        monkeypatch.delenv(var, raising=False)

    assert auto_discover_providers() == []

    # Only Groq present
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_1234567890")
    groq_only = auto_discover_providers()
    assert [p.name for p in groq_only] == ["groq"]
    assert isinstance(groq_only[0], GroqProvider)

    # Both Gemini and Groq present -> default order puts Gemini then Groq
    monkeypatch.setenv("GEMINI_API_KEY", "AIza_test_gemini_key")
    both = auto_discover_providers()
    assert [p.name for p in both] == ["gemini", "groq"]
    assert isinstance(both[0], GeminiProvider)
    assert isinstance(both[1], GroqProvider)

    # Custom order preference from .env: ANCHOR_PROVIDER_PREFERENCE=groq,gemini
    monkeypatch.setenv("ANCHOR_PROVIDER_PREFERENCE", "groq,gemini")
    swapped = auto_discover_providers()
    assert [p.name for p in swapped] == ["groq", "gemini"]


@pytest.mark.unit
async def test_gemini_and_groq_provider_http_payloads_and_cascade_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_requests: list[tuple[str, dict[str, str], dict[str, object]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        headers = dict(request.headers)
        captured_requests.append((str(request.url), headers, body))

        if "generativelanguage.googleapis.com" in str(request.url):
            # Simulate Gemini 429 rate limit to test automatic fallback to Groq!
            return httpx.Response(429, json={"error": {"message": "rate limited"}})
        if "api.groq.com" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"content": "Anchor runs locally with SQLite FTS5 [Document 1]."}}
                    ]
                },
            )
        return httpx.Response(404)

    mock_transport = httpx.MockTransport(handler)
    gemini = GeminiProvider(
        api_key="AIza_test_key",
        model="gemini-2.5-flash",
        transport=mock_transport,
    )
    groq = GroqProvider(
        api_key="gsk_test_key",
        model="llama-3.3-70b-versatile",
        transport=mock_transport,
    )

    # Direct Gemini failure raises retryable ProviderError
    with pytest.raises(ProviderError) as exc_info:
        await gemini.generate(
            [
                {"role": "system", "content": "Be grounded."},
                {"role": "user", "content": "What is Anchor?"},
            ],
            json_mode=True,
        )
    assert exc_info.value.retryable is True
    assert captured_requests[0][1].get("x-goog-api-key") == "AIza_test_key"
    assert "key=" not in captured_requests[0][0]  # secret never in URL!
    assert captured_requests[0][2]["generationConfig"]["responseMimeType"] == "application/json"  # type: ignore[index]

    # AnchorEngine auto-discovers Gemini -> Groq from .env and falls back cleanly on 429
    cfg = PipelineConfig()
    cfg.store.backend = "memory"
    cfg.generation.max_retries = 0
    engine = AnchorEngine(config=cfg, providers=[gemini, groq])
    await engine.initialize(warmup=False)
    try:
        await engine.ingest(
            DocumentInput(
                document_id="d1",
                tenant_id="default",
                collection_id="default",
                source_uri="readme.md",
                display_name="README",
                content="Anchor runs locally with SQLite FTS5.",
                acl=ACL(visibility="public"),
            )
        )
        ans = await engine.answer("How does Anchor run locally?")
        assert ans.provider_used == "groq"
        assert "SQLite FTS5" in ans.answer
        assert ans.flags.provider_fallback is True
    finally:
        await engine.close()


@pytest.mark.unit
def test_gemini_embedder_factory_and_engine_env_auto_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ANCHOR_DISABLE_DOTENV", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text("GROQ_API_KEY=gsk_from_dotenv_file\n", encoding="utf-8")

    cfg = PipelineConfig()
    cfg.store.backend = "memory"
    cfg.retrieval.embedder.provider = "gemini"
    cfg.retrieval.embedder.model = "text-embedding-004"
    cfg.retrieval.embedder.dimension = 768
    cfg.retrieval.embedder.api_key = "AIza_embed_key"

    emb = build_embedder(cfg.retrieval.embedder)
    assert isinstance(emb, GeminiEmbedder)
    assert emb.dimension == 768

    # Engine picks up GROQ_API_KEY automatically from .env when providers not hardcoded
    engine = AnchorEngine(config=cfg, env_path=env_file, embedder=build_embedder(PipelineConfig().retrieval.embedder))
    assert [p.name for p in engine.providers] == ["groq"]
