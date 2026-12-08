"""Unit tests for scoped semantic cache isolation, invalidation, LRU eviction, and disallow rules."""

from __future__ import annotations

from pathlib import Path

import pytest

from anchor.cache.semantic import EmbeddedCacheBackend, SemanticCache, normalize_query
from anchor.core.models import AnswerResponse, Principal, QueryOutcomeFlags


def _make_answer(answer_text: str, *, flags: QueryOutcomeFlags | None = None) -> AnswerResponse:
    return AnswerResponse(
        trace_id="tr-orig",
        lane="simple",
        index_generation="gen-1",
        collection_version="ver-1",
        answer=answer_text,
        citations=[],
        flags=flags or QueryOutcomeFlags(),
    )


@pytest.mark.unit
async def test_semantic_cache_enforces_tenant_acl_and_version_isolation(tmp_path: Path) -> None:
    backend = EmbeddedCacheBackend(tmp_path / "cache.db")
    await backend.initialize()
    cache = SemanticCache(backend=backend, threshold=0.95, max_entries=100, ttl_s=3600)

    alice_eng = Principal(tenant_id="acme", user_id="alice", roles=["eng"])
    bob_hr = Principal(tenant_id="acme", user_id="bob", roles=["hr"])
    other_tenant = Principal(tenant_id="globex", user_id="alice", roles=["eng"])

    try:
        resp = _make_answer("Engineering runbook answer")
        await cache.put(
            principal=alice_eng,
            collection_id="kb",
            collection_version="v1",
            index_generation="gen1",
            query="How do we deploy?",
            query_embedding=[1.0, 0.0, 0.0],
            response=resp,
        )

        # Exact normalized match for same scope hits
        hit = await cache.get(
            principal=alice_eng,
            collection_id="kb",
            collection_version="v1",
            index_generation="gen1",
            query="  how  do we DEPLOY? ",
            query_embedding=[1.0, 0.0, 0.0],
        )
        assert hit is not None
        assert hit.answer == "Engineering runbook answer"
        assert hit.cache_hit is True

        # Semantic similarity >= 0.95 for same scope hits
        sim_hit = await cache.get(
            principal=alice_eng,
            collection_id="kb",
            collection_version="v1",
            index_generation="gen1",
            query="How should we deploy to prod?",
            query_embedding=[0.99, 0.14, 0.0],
        )
        assert sim_hit is not None

        # Different ACL scope MUST MISS
        assert (
            await cache.get(
                principal=bob_hr,
                collection_id="kb",
                collection_version="v1",
                index_generation="gen1",
                query="How do we deploy?",
                query_embedding=[1.0, 0.0, 0.0],
            )
            is None
        )

        # Different tenant MUST MISS
        assert (
            await cache.get(
                principal=other_tenant,
                collection_id="kb",
                collection_version="v1",
                index_generation="gen1",
                query="How do we deploy?",
                query_embedding=[1.0, 0.0, 0.0],
            )
            is None
        )

        # Different collection version MUST MISS
        assert (
            await cache.get(
                principal=alice_eng,
                collection_id="kb",
                collection_version="v2",
                index_generation="gen1",
                query="How do we deploy?",
                query_embedding=[1.0, 0.0, 0.0],
            )
            is None
        )
    finally:
        await backend.close()


@pytest.mark.unit
async def test_semantic_cache_refuses_uncacheable_outcomes_and_evicts_lru(tmp_path: Path) -> None:
    backend = EmbeddedCacheBackend(tmp_path / "cache_lru.db")
    await backend.initialize()
    cache = SemanticCache(backend=backend, threshold=0.95, max_entries=2, ttl_s=3600)
    principal = Principal(tenant_id="acme", user_id="alice", roles=["eng"])

    try:
        # Uncacheable outputs must be ignored
        for bad_flags in [
            QueryOutcomeFlags(multi_turn=True),
            QueryOutcomeFlags(error=True),
            QueryOutcomeFlags(extractive_fallback=True),
            QueryOutcomeFlags(truncated=True),
            QueryOutcomeFlags(fail_open_low_confidence=True),
            QueryOutcomeFlags(degraded=True),
        ]:
            await cache.put(
                principal=principal,
                collection_id="kb",
                collection_version="v1",
                index_generation="gen1",
                query="bad query",
                query_embedding=[1.0, 0.0],
                response=_make_answer("should not cache", flags=bad_flags),
            )
        assert (
            await cache.get(
                principal=principal,
                collection_id="kb",
                collection_version="v1",
                index_generation="gen1",
                query="bad query",
                query_embedding=[1.0, 0.0],
            )
            is None
        )

        # LRU capacity = 2
        for idx in range(3):
            await cache.put(
                principal=principal,
                collection_id="kb",
                collection_version="v1",
                index_generation="gen1",
                query=f"query {idx}",
                query_embedding=[1.0 if idx == 0 else 0.0, float(idx)],
                response=_make_answer(f"ans {idx}"),
            )

        assert (
            await cache.get(
                principal=principal,
                collection_id="kb",
                collection_version="v1",
                index_generation="gen1",
                query="query 0",
                query_embedding=None,
            )
            is None
        )
        assert (
            await cache.get(
                principal=principal,
                collection_id="kb",
                collection_version="v1",
                index_generation="gen1",
                query="query 2",
                query_embedding=None,
            )
            is not None
        )
    finally:
        await backend.close()


@pytest.mark.unit
def test_normalize_query() -> None:
    assert normalize_query("  Hello,   World! \n") == "hello, world!"
