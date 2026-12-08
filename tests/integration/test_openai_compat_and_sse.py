"""Integration tests for SSE /v1/answer streaming and OpenAI-compatible /v1/chat/completions."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from anchor.api.app import create_app
from anchor.core.config import PipelineConfig
from anchor.generate.providers import StaticTestProvider
from anchor.security.auth import AuthManager


@pytest.mark.integration
def test_sse_streaming_and_openai_compatible_chat_completions(tmp_path: Path) -> None:
    cfg = PipelineConfig()
    cfg.store.backend = "embedded"
    cfg.store.data_dir = str(tmp_path / "data_sse")

    async def stream_handler(messages: list[dict[str, str]], **kwargs: object) -> str:
        return "<think>hidden reasoning</think>Anchor supports SSE and OpenAI-compatible chat [Document 1]."

    mock_provider = StaticTestProvider(name="local-mock", policy="local", handler=stream_handler)
    auth = AuthManager(allow_anonymous=True)
    app = create_app(config=cfg, auth_manager=auth, providers=[mock_provider])

    with TestClient(app) as client:
        client.post(
            "/v1/documents",
            json={
                "collection_id": "default",
                "display_name": "API Spec",
                "source_uri": "spec.md",
                "content": "Anchor provides SSE streaming with step, token, done events and an OpenAI-compatible /v1/chat/completions endpoint.",
                "acl": {"visibility": "public"},
            },
        )

        # 1. SSE /v1/answer?stream=true (or body stream: true)
        with client.stream(
            "POST",
            "/v1/answer/stream",
            json={"collection_id": "default", "query": "What streaming events does Anchor emit?"},
        ) as resp:
            assert resp.status_code == 200
            body_text = "".join(resp.iter_text())
        assert "event: step" in body_text
        assert "event: token" in body_text
        assert "event: done" in body_text
        assert "<think>" not in body_text
        assert "hidden reasoning" not in body_text

        # 2. OpenAI-compatible non-streaming /v1/chat/completions
        oai_resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "anchor-engine",
                "messages": [{"role": "user", "content": "What streaming events does Anchor emit?"}],
                "stream": False,
            },
        )
        assert oai_resp.status_code == 200
        oai_json = oai_resp.json()
        assert oai_json["object"] == "chat.completion"
        assert "choices" in oai_json
        assert "SSE" in oai_json["choices"][0]["message"]["content"]
        assert "anchor" in oai_json
        assert oai_json["anchor"]["trace_id"].startswith("tr_")

        # 3. OpenAI-compatible streaming /v1/chat/completions
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "anchor-engine",
                "messages": [{"role": "user", "content": "Tell me about /v1/chat/completions"}],
                "stream": True,
            },
        ) as sresp:
            assert sresp.status_code == 200
            lines = [ln for ln in sresp.iter_lines() if ln]
        assert any(ln.startswith("data: ") and ln != "data: [DONE]" for ln in lines)
        assert lines[-1] == "data: [DONE]"
        first_chunk = json.loads(lines[0][6:])
        assert first_chunk["object"] == "chat.completion.chunk"
