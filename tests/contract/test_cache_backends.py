"""Conformance tests shared by the semantic-cache backends (memory, embedded SQLite, Redis)."""

from __future__ import annotations

import asyncio
import os
import uuid
from pathlib import Path

import pytest

from anchor.cache.semantic import EmbeddedCacheBackend, InMemoryCacheBackend, SemanticCache
from anchor.core.interfaces import CacheBackend
from anchor.core.models import AnswerResponse, Principal


@pytest.fixture(params=["memory", "embedded", "redis"])
async def backend(request: pytest.FixtureRequest, tmp_path: Path) -> CacheBackend:
    if request.param == "memory":
        b: CacheBackend = InMemoryCacheBackend()
    elif request.param == "embedded":
        b = EmbeddedCacheBackend(tmp_path / "cache.db")
    else:
        url = os.environ.get("ANCHOR_TEST_REDIS_URL")
        if not url:
            pytest.skip("set ANCHOR_TEST_REDIS_URL to run the Redis cache conformance suite")
        pytest.importorskip("redis")
        from anchor.cache.redis_backend import RedisCacheBackend

        b = RedisCacheBackend(url, prefix=f"anchor-test-{uuid.uuid4().hex[:8]}")
    await b.initialize()  # type: ignore[attr-defined]
    try:
        yield b
    finally:
        try:
            await b.flush_all()
        finally:
            await b.close()  # type: ignore[attr-defined]


def _answer(text: str) -> AnswerResponse:
    return AnswerResponse(
        trace_id="tr_x",
        lane="simple",
        index_generation="gen_1",
        collection_version="v1",
        answer=text,
        citations=[],
    )


@pytest.mark.contract
async def test_cache_isolation_hits_and_invalidation(backend: CacheBackend) -> None:
    cache = SemanticCache(backend=backend, threshold=0.9)
    alice = Principal(tenant_id="t1", user_id="alice", roles=["eng"])
    bob = Principal(tenant_id="t1", user_id="bob", roles=["hr"])
    other_tenant = Principal(tenant_id="t2", user_id="alice", roles=["eng"])
    scope = {"collection_id": "kb", "collection_version": "v1", "index_generation": "gen_1"}

    stored = await cache.put(
        principal=alice, query="What is X?", query_embedding=[1.0, 0.0], response=_answer("X is 1"), **scope
    )
    assert stored is True

    hit = await cache.get(principal=alice, query="what is  x?", query_embedding=None, **scope)
    assert hit is not None and hit.cache_hit and hit.answer == "X is 1"
    semantic = await cache.get(principal=alice, query="Explain X", query_embedding=[0.99, 0.05], **scope)
    assert semantic is not None

    assert await cache.get(principal=bob, query="What is X?", query_embedding=[1.0, 0.0], **scope) is None
    assert await cache.get(principal=other_tenant, query="What is X?", query_embedding=[1.0, 0.0], **scope) is None

    await cache.invalidate_collection("t1", "kb")
    assert await cache.get(principal=alice, query="What is X?", query_embedding=[1.0, 0.0], **scope) is None


@pytest.mark.contract
async def test_cache_respects_capacity(backend: CacheBackend) -> None:
    cache = SemanticCache(backend=backend, max_entries=50, max_entries_per_tenant=3)
    p = Principal(tenant_id="t1", user_id="u")
    scope = {"collection_id": "kb", "collection_version": "v1", "index_generation": "gen_1"}
    for i in range(8):
        await cache.put(principal=p, query=f"q{i}", query_embedding=None, response=_answer(str(i)), **scope)
    stats = await backend.stats()
    assert stats["entries"] <= 3


@pytest.mark.contract
@pytest.mark.parametrize("backend", ["redis"], indirect=True)
async def test_redis_capacity_and_expiry_across_scopes(backend: CacheBackend) -> None:
    async def put(scope: str, tenant: str, query: str, *, ttl: int = 60) -> None:
        await backend.put_entry(
            scope_key=scope,
            collection_key=f"{tenant}/docs",
            normalized_query=query,
            tenant_id=tenant,
            payload={"query": query},
            embedding=None,
            ttl_s=ttl,
            max_entries_per_tenant=2,
            max_entries=3,
        )

    await put("alice", "tenant-a", "old")
    await put("alice", "tenant-a", "keep")
    await put("bob", "tenant-a", "new")
    assert await backend.get_exact("alice", "old") is None
    assert await backend.get_exact("alice", "keep") == {"query": "keep"}
    assert await backend.get_exact("bob", "new") == {"query": "new"}

    await put("carol", "tenant-b", "first")
    await put("carol", "tenant-b", "second")
    assert await backend.get_exact("alice", "keep") is None
    assert (await backend.stats())["entries"] == 3

    await put("carol", "tenant-b", "first", ttl=1)
    await put("carol", "tenant-b", "second")
    assert await backend.get_exact("carol", "first") == {"query": "first"}
    async with asyncio.timeout(5):
        while await backend.get_exact("carol", "first") is not None:
            await asyncio.sleep(0.05)
    assert await backend.get_exact("carol", "second") == {"query": "second"}
    assert (await backend.stats())["entries"] == 2
    assert await backend.invalidate_collection("tenant-b/docs") == 1
    assert await backend.get_exact("bob", "new") == {"query": "new"}
