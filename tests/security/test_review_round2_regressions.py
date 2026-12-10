"""Regression tests for the second (parallel) code-review round."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from anchor.api.app import create_app
from anchor.control.agentic import AgenticRunner
from anchor.core.config import PipelineConfig, VerifyConfig
from anchor.core.errors import ValidationError
from anchor.core.models import ACL, ChunkRecord, Principal, ScoredChunk
from anchor.eval.metrics import ndcg_at_k
from anchor.generate.cascade import ProviderCascade
from anchor.generate.providers import StaticTestProvider
from anchor.generate.verifier import ClaimCitationVerifier
from anchor.ingest.parsers import parse_html_text
from anchor.retrieve.context import ContextBuilder
from anchor.retrieve.embedders import HashDenseEmbedder
from anchor.retrieve.rerankers import calibrate_logit_score
from anchor.security.acl import compile_sqlite_metadata_where
from anchor.security.auth import AuthManager
from anchor.store._utils import build_fts5_match_query
from anchor.store.memory import InMemoryStore


def _client(tmp_path: Path) -> TestClient:
    cfg = PipelineConfig()
    cfg.store.data_dir = str(tmp_path / "data")
    auth = AuthManager(api_keys_raw="a-key:acme:alice:eng;b-key:acme:bob:eng")
    return TestClient(create_app(config=cfg, auth_manager=auth, providers=[]))


def test_inline_ingests_without_ids_never_overwrite_each_other(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        ids = {
            client.post(
                "/v1/documents", headers=h, json={"content": f"note number {i} about topic {i}"}
            ).json()["document_id"]
            for i, h in enumerate([{"X-API-Key": "a-key"}, {"X-API-Key": "a-key"}, {"X-API-Key": "b-key"}])
        }
        assert len(ids) == 3
        blank = client.post("/v1/documents", headers={"X-API-Key": "a-key"}, json={"content": "   "})
        assert blank.status_code == 422


def test_nested_metadata_filter_values_are_rejected_not_500(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        for flt in ({"k": {"x": 1}}, {"k": [{"x": 1}]}):
            r = client.post(
                "/v1/search", headers={"X-API-Key": "a-key"}, json={"query": "cats", "metadata_filter": flt}
            )
            assert r.status_code == 422, r.text
    with pytest.raises(ValidationError):
        compile_sqlite_metadata_where({"k": {"x": 1}})


def test_html_edge_cases_and_nested_blocks() -> None:
    assert parse_html_text("   ").segments == []
    assert isinstance(parse_html_text("<!-- only a comment -->").segments, list)  # no crash
    xhtml = '<?xml version="1.0" encoding="utf-8"?><html><body><p>Hello XHTML</p></body></html>'
    assert "Hello XHTML" in " ".join(s.text for s in parse_html_text(xhtml).segments)
    doc = parse_html_text("<html><body><ul><li><p>Alpha item</p></li></ul></body></html>")
    assert " ".join(s.text for s in doc.segments).count("Alpha item") == 1


def test_nan_rerank_scores_rank_last() -> None:
    assert calibrate_logit_score(math.nan) == 0.0
    assert calibrate_logit_score(math.inf) == 0.0


def test_unicode_queries_are_searchable() -> None:
    assert build_fts5_match_query("café дом 東京")
    assert "café" in build_fts5_match_query("café")
    assert any(HashDenseEmbedder(64)._encode_one("数据库超时配置"))


async def test_context_builder_respects_budget_even_for_first_block() -> None:
    chunk = ChunkRecord(
        chunk_id="c",
        tenant_id="t",
        collection_id="k",
        generation_id="g",
        document_id="d",
        text="word " * 3000,
        acl=ACL(visibility="public"),
    )
    built = await ContextBuilder(store=InMemoryStore(), token_budget=500, expand_parents=False).build(
        tenant_id="t", collection_id="k", principal=Principal(), scored_chunks=[ScoredChunk(chunk=chunk)]
    )
    assert built.estimated_tokens <= 520


async def test_empty_llm_answers_are_not_success_or_verified() -> None:
    assert ClaimCitationVerifier(VerifyConfig()).verify("", [], []).verified is False
    empty = StaticTestProvider(name="empty", handler=lambda *a, **k: "   ")
    res = await ProviderCascade(providers=[empty]).generate_with_fallback(
        messages=[{"role": "user", "content": "q"}]
    )
    assert res.extractive_fallback is True


def test_agentic_splits_multi_part_questions() -> None:
    parts = AgenticRunner._decompose_query("What is GDPR? What is HIPAA?")
    assert "What is GDPR" in parts and "What is HIPAA" in parts
    parts = AgenticRunner._decompose_query("refund policy; shipping policy")
    assert "refund policy" in parts and "shipping policy" in parts


def test_ndcg_never_exceeds_one_with_duplicate_documents() -> None:
    assert ndcg_at_k({"A"}, list(dict.fromkeys(["A", "A", "A", "B"])), 10) <= 1.0


def test_router_keeps_simple_questions_simple() -> None:
    from anchor.retrieve.router import AdaptiveQueryRouter

    assert AdaptiveQueryRouter().route("Can I upload multiple files?").lane != "complex"


async def test_gemini_embeddings_are_batched_by_100() -> None:
    import httpx

    from anchor.retrieve.embedders import GeminiEmbedder

    sizes: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        reqs = json.loads(request.content)["requests"]
        sizes.append(len(reqs))
        return httpx.Response(200, json={"embeddings": [{"values": [1.0, 0.0]} for _ in reqs]})

    emb = GeminiEmbedder(api_key="k", dimension=2, transport=httpx.MockTransport(handler))
    vecs = await emb.embed_documents([f"t{i}" for i in range(250)])
    assert len(vecs) == 250 and sizes == [100, 100, 50]


async def test_streaming_regenerates_unsupported_answers_like_run() -> None:
    from anchor.sdk.engine import AnchorEngine

    calls = {"n": 0}

    def handler(messages: list[dict[str, str]], **_: object) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            return "Unicorns govern the moon colony since 1802 according to sources."
        return "Deployments use blue green releases with automated rollback [Document 1]."

    cfg = PipelineConfig()
    cfg.store.backend = "memory"
    cfg.generation.verify.on_unsupported = "regenerate"
    provider = StaticTestProvider(name="p", policy="local", handler=handler)
    async with AnchorEngine(config=cfg, providers=[provider]) as engine:
        await engine.ingest_text(
            "Deployments use blue green releases with automated rollback.",
            display_name="ops.md",
            visibility="public",
        )
        events = [
            e async for e in engine.stream_answer("How do deployments release?", principal=Principal(user_id="u"))
        ]
    done = next(d for ev, d in events if ev == "done")
    assert "Unicorns" not in done["answer"]
    assert done["verified"] is True


@pytest.mark.unit
def test_remote_embedder_defaults_follow_selected_provider() -> None:
    config = PipelineConfig.model_validate({"retrieval": {"embedder": {"provider": "gemini"}}})
    assert config.retrieval.embedder.model == "text-embedding-004"
    assert config.retrieval.embedder.dimension == 768
    config = PipelineConfig.model_validate({"retrieval": {"embedder": {"provider": "openai_compatible"}}})
    assert config.retrieval.embedder.model == "text-embedding-3-small"
    assert config.retrieval.embedder.dimension == 1536


@pytest.mark.unit
def test_embedded_store_refuses_future_schema_without_writing(tmp_path: Path) -> None:
    import sqlite3

    from anchor.store.embedded import EmbeddedStore

    db = tmp_path / "future.db"
    conn = sqlite3.connect(db)
    conn.execute("PRAGMA user_version = 999")
    before = conn.execute("SELECT name, sql FROM sqlite_schema ORDER BY name").fetchall()
    with pytest.raises(RuntimeError, match="exceeds supported version"):
        EmbeddedStore._migrate(conn)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 999
    assert conn.execute("SELECT name, sql FROM sqlite_schema ORDER BY name").fetchall() == before
    conn.close()


@pytest.mark.unit
async def test_source_sync_namespaces_documents_and_removes_disappeared_rows() -> None:
    from anchor.sdk.engine import AnchorEngine

    cfg = PipelineConfig()
    cfg.store.backend = "memory"
    async with AnchorEngine(config=cfg, providers=[]) as engine:
        first = {"documents": [{"document_id": "same", "source_uri": "file.md",
                                  "display_name": "File", "content": "first source has substantial content"}]}
        second = {"documents": [{"document_id": "same", "source_uri": "file.md",
                                   "display_name": "File", "content": "second source has different substantial content"}]}
        await engine.sync_source(source_type="push", connector_config=first,
                                 tenant_id="tenant", collection_id="docs", source_id="source-a")
        await engine.sync_source(source_type="push", connector_config=second,
                                 tenant_id="tenant", collection_id="docs", source_id="source-b")
        docs = await engine.store.list_documents("tenant", "docs")
        assert len(docs) == 2 and len({d.document_id for d in docs}) == 2
        first["documents"] = []
        await engine.sync_source(source_type="push", connector_config=first,
                                 tenant_id="tenant", collection_id="docs", source_id="source-a")
        remaining = await engine.store.list_documents("tenant", "docs")
        assert len(remaining) == 1
        assert remaining[0].metadata["registered_source_id"] == "source-b"


@pytest.mark.unit
async def test_source_sync_preserves_documents_when_enumeration_skips_files(tmp_path: Path) -> None:
    from anchor.sdk.engine import AnchorEngine

    cfg = PipelineConfig()
    cfg.store.backend = "memory"
    cfg.store.data_dir = str(tmp_path / "state")
    source = tmp_path / "source"
    source.mkdir()
    (source / "large.txt").write_text("original file with enough text to index", encoding="utf-8")
    (source / "removed.txt").write_text("another original file to index", encoding="utf-8")
    sync = dict(source_type="filesystem", tenant_id="tenant", collection_id="docs", source_id="files")
    async with AnchorEngine(config=cfg, providers=[]) as engine:
        await engine.sync_source(**sync, connector_config={"root_dir": str(source)})
        (source / "removed.txt").unlink()
        await engine.sync_source(**sync, connector_config={"root_dir": str(source), "max_file_bytes": 1})
        retained = await engine.store.list_documents("tenant", "docs")
        assert {doc.display_name for doc in retained} == {"large.txt", "removed.txt"}

        await engine.sync_source(**sync, connector_config={"root_dir": str(source)})
        remaining = await engine.store.list_documents("tenant", "docs")
        assert [doc.display_name for doc in remaining] == ["large.txt"]


@pytest.mark.unit
async def test_failed_source_sync_invalidates_cache_after_partial_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import AsyncMock

    from anchor.core.errors import IngestionError
    from anchor.sdk.engine import AnchorEngine

    cfg = PipelineConfig()
    cfg.store.backend = "memory"
    cfg.store.data_dir = str(tmp_path)
    async with AnchorEngine(config=cfg, providers=[]) as engine:
        invalidate = AsyncMock()
        monkeypatch.setattr(engine.cache, "invalidate_collection", invalidate)
        with pytest.raises(IngestionError, match="No indexable text"):
            await engine.sync_source(
                source_type="push", tenant_id="tenant", collection_id="docs", source_id="push",
                connector_config={"documents": [
                    {"source_uri": "good.txt", "display_name": "good.txt", "content": "One usable item."},
                    {"source_uri": "empty.txt", "display_name": "empty.txt", "content": ""},
                ]},
            )
        invalidate.assert_awaited_once_with("tenant", "docs")
        assert len(await engine.store.list_documents("tenant", "docs")) == 1


@pytest.mark.integration
def test_docs_csp_allows_the_initializer_and_has_a_script_hash() -> None:
    from fastapi.testclient import TestClient

    from anchor.api.app import create_app

    cfg = PipelineConfig()
    cfg.store.backend = "memory"
    app = create_app(config=cfg, auth_manager=AuthManager(api_keys_raw="reader:tenant:reader:reader"), serve_console=False)
    with TestClient(app) as client:
        response = client.get("/docs")
    assert response.status_code == 200
    policy = response.headers["content-security-policy"]
    assert "sha256-" in policy and "swagger-ui-dist@5" in policy
    assert "script-src 'self'" not in policy
    assert "script-src https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/" in policy


@pytest.mark.unit
async def test_purge_waits_for_query_pinned_before_generation_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from anchor.core.models import Principal
    from anchor.sdk.engine import AnchorEngine

    cfg = PipelineConfig()
    cfg.store.backend = "memory"
    cfg.store.data_dir = str(tmp_path)
    cfg.store.keep_retired_generations = 0
    async with AnchorEngine(config=cfg, providers=[]) as engine:
        indexed = await engine.ingest_text("Only the old generation contains the original atlas.", visibility="public")
        ready = asyncio.Event()
        resume = asyncio.Event()
        retrieve = engine.retriever.retrieve_and_rerank

        async def pause_retrieval(**kwargs):
            ready.set()
            await resume.wait()
            return await retrieve(**kwargs)

        monkeypatch.setattr(engine.retriever, "retrieve_and_rerank", pause_retrieval)
        reader = asyncio.create_task(engine.search("What contains the original atlas?", principal=Principal(user_id="reader")))
        try:
            async with asyncio.timeout(5):
                await ready.wait()
                replacement = await engine.store.create_generation("default", "default")
                await engine.store.activate_generation("default", "default", replacement.generation_id)
                purge = asyncio.create_task(engine.purge_generations("default", "default", keep_retired=0))
                try:
                    await asyncio.sleep(0)
                    assert not purge.done()
                    resume.set()
                    response = await reader
                    assert response.index_generation == indexed.generation_id
                    assert response.results
                    assert all(result.chunk.generation_id == indexed.generation_id for result in response.results)
                    assert await purge == 1
                finally:
                    if not purge.done():
                        purge.cancel()
                        await asyncio.gather(purge, return_exceptions=True)
        finally:
            if not reader.done():
                reader.cancel()
                await asyncio.gather(reader, return_exceptions=True)
