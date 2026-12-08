"""Control-loop fault-injection tests for CRAG state machine invariants."""

from __future__ import annotations

import json
from typing import Any

import pytest

from anchor.cache.semantic import InMemoryCacheBackend, SemanticCache
from anchor.control.state_machine import CRAGController
from anchor.core.config import PipelineConfig
from anchor.core.models import ACL, ChunkRecord, DocumentRecord, Principal
from anchor.generate.cascade import ProviderCascade
from anchor.generate.providers import StaticTestProvider
from anchor.retrieve.embedders import HashDenseEmbedder
from anchor.retrieve.hybrid import HybridRetriever
from anchor.retrieve.rerankers import LexicalCrossEncoderReranker
from anchor.retrieve.router import AdaptiveQueryRouter
from anchor.store.memory import InMemoryStore


async def _seed_kb(store: InMemoryStore, embedder: HashDenseEmbedder) -> None:
    col = await store.ensure_collection("t1", "kb")
    docs = [
        ("d1", "Runbook", "To rotate API keys, call POST /v1/admin/keys/rotate and update .env."),
        ("d2", "SLA", "Anchor targets cache hit latency under 50ms and zero unhandled 500 errors."),
    ]
    for did, title, txt in docs:
        c = ChunkRecord(
            chunk_id=f"c_{did}",
            tenant_id="t1",
            collection_id="kb",
            generation_id=col.active_generation_id,
            document_id=did,
            text=txt,
            display_name=title,
            acl=ACL(visibility="public"),
            embedding=await embedder.embed_query(txt),
        )
        await store.upsert_document_and_chunks(
            DocumentRecord(
                document_id=did,
                tenant_id="t1",
                collection_id="kb",
                generation_id=col.active_generation_id,
                source_uri=f"docs/{did}.md",
                display_name=title,
                content_hash=did,
                acl=ACL(visibility="public"),
            ),
            [c],
        )


@pytest.mark.control_loop
async def test_confidence_gate_skips_grader_llm_call_when_confident() -> None:
    store = InMemoryStore()
    embedder = HashDenseEmbedder(dimension=64)
    await _seed_kb(store, embedder)

    calls: list[str] = []

    def handler(messages: list[dict[str, str]], **kwargs: Any) -> str:
        calls.append(messages[0]["content"])
        return "Cache hit latency is under 50ms [Document 1]."

    provider = StaticTestProvider(name="mock", policy="local", handler=handler)
    cfg = PipelineConfig()
    cfg.retrieval.confidence_threshold = 0.25  # low threshold so confident match skips grader
    ctrl = CRAGController(
        store=store,
        retriever=HybridRetriever(store=store, embedder=embedder, reranker=LexicalCrossEncoderReranker()),
        router=AdaptiveQueryRouter(cfg.retrieval.router),
        cache=SemanticCache(backend=InMemoryCacheBackend()),
        cascade=ProviderCascade(providers=[provider], config=cfg.generation),
        config=cfg,
    )

    resp = await ctrl.run(
        query="What is the cache hit latency target?",
        principal=Principal(tenant_id="t1", user_id="u1"),
        collection_id="kb",
    )
    assert resp.degraded is False
    assert resp.llm_calls == 1  # generation only, zero grader calls!
    assert len(calls) == 1


@pytest.mark.control_loop
async def test_crag_bounded_rewrites_and_honest_degradation() -> None:
    store = InMemoryStore()
    embedder = HashDenseEmbedder(dimension=64)
    await _seed_kb(store, embedder)

    grader_calls = 0
    rewrite_calls = 0

    def handler(messages: list[dict[str, str]], **kwargs: Any) -> str:
        nonlocal grader_calls, rewrite_calls
        sys_prompt = messages[0]["content"].lower()
        if "grade" in sys_prompt:
            grader_calls += 1
            return json.dumps({"grades": [{"chunk_index": 0, "relevant": False, "reason": "off-topic"}]})
        if "rewrite" in sys_prompt:
            rewrite_calls += 1
            return json.dumps({"rewritten_query": f"rewritten attempt {rewrite_calls}"})
        return "Should not generate when 0 relevant"

    provider = StaticTestProvider(name="mock", policy="local", handler=handler)
    cfg = PipelineConfig()
    cfg.retrieval.confidence_threshold = 0.99  # force grading
    cfg.retrieval.lanes.complex.max_rewrites = 3
    ctrl = CRAGController(
        store=store,
        retriever=HybridRetriever(store=store, embedder=embedder, reranker=LexicalCrossEncoderReranker()),
        router=AdaptiveQueryRouter(cfg.retrieval.router),
        cache=SemanticCache(backend=InMemoryCacheBackend()),
        cascade=ProviderCascade(providers=[provider], config=cfg.generation),
        config=cfg,
    )

    resp = await ctrl.run(
        query="Compare quantum propulsion vs nuclear thermal thrust trade-offs in detail.",
        principal=Principal(tenant_id="t1", user_id="u1"),
        collection_id="kb",
    )
    assert resp.lane == "complex"
    assert resp.degraded is True
    assert resp.degradation_reason == "insufficient_context"
    assert rewrite_calls == 3
    assert grader_calls == 4  # initial + 3 rewrites
    assert resp.flags.is_cacheable() is False


@pytest.mark.control_loop
async def test_grader_error_fail_open_marks_uncacheable_and_fail_closed_abstains() -> None:
    store = InMemoryStore()
    embedder = HashDenseEmbedder(dimension=64)
    await _seed_kb(store, embedder)

    def broken_grader_handler(messages: list[dict[str, str]], **kwargs: Any) -> str:
        if "grade" in messages[0]["content"].lower():
            return "NOT VALID JSON AT ALL"
        return "To rotate keys call POST /v1/admin/keys/rotate [Document 1]."

    provider = StaticTestProvider(name="mock", policy="local", handler=broken_grader_handler)

    # 1. fail_open: serves answer, but flags fail_open_low_confidence so NOT cached
    cfg_open = PipelineConfig()
    cfg_open.retrieval.confidence_threshold = 0.99
    cfg_open.retrieval.grader_failure = "fail_open"
    cache_open = SemanticCache(backend=InMemoryCacheBackend())
    ctrl_open = CRAGController(
        store=store,
        retriever=HybridRetriever(store=store, embedder=embedder, reranker=LexicalCrossEncoderReranker()),
        router=AdaptiveQueryRouter(cfg_open.retrieval.router),
        cache=cache_open,
        cascade=ProviderCascade(providers=[provider], config=cfg_open.generation),
        config=cfg_open,
    )
    r_open = await ctrl_open.run(
        query="How do I rotate API keys?",
        principal=Principal(tenant_id="t1", user_id="u1"),
        collection_id="kb",
    )
    assert r_open.degraded is False
    assert r_open.flags.fail_open_low_confidence is True
    assert r_open.flags.is_cacheable() is False
    assert (await cache_open.stats())["entries"] == 0

    # 2. fail_closed: degrades honestly
    cfg_closed = PipelineConfig()
    cfg_closed.retrieval.confidence_threshold = 0.99
    cfg_closed.retrieval.grader_failure = "fail_closed"
    ctrl_closed = CRAGController(
        store=store,
        retriever=HybridRetriever(store=store, embedder=embedder, reranker=LexicalCrossEncoderReranker()),
        router=AdaptiveQueryRouter(cfg_closed.retrieval.router),
        cache=SemanticCache(backend=InMemoryCacheBackend()),
        cascade=ProviderCascade(providers=[provider], config=cfg_closed.generation),
        config=cfg_closed,
    )
    r_closed = await ctrl_closed.run(
        query="How do I rotate API keys?",
        principal=Principal(tenant_id="t1", user_id="u1"),
        collection_id="kb",
    )
    assert r_closed.degraded is True
    assert r_closed.degradation_reason == "insufficient_context"
