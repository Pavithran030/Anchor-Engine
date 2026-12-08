"""Contract conformance tests shared across Store adapters (InMemoryStore & EmbeddedStore)."""

from __future__ import annotations

from pathlib import Path

import pytest

from anchor.core.interfaces import Store
from anchor.core.models import ACL, ChunkRecord, DocumentRecord, Principal
from anchor.store.embedded import EmbeddedStore
from anchor.store.memory import InMemoryStore


def _unit_vec(index: int, dim: int = 8) -> list[float]:
    vec = [0.0] * dim
    vec[index % dim] = 1.0
    return vec


@pytest.fixture(params=["memory", "embedded"])
async def store(request: pytest.FixtureRequest, tmp_path: Path) -> Store:
    if request.param == "memory":
        adapter: Store = InMemoryStore()
    else:
        adapter = EmbeddedStore(tmp_path / "anchor_store.db")
    await adapter.initialize()
    yield adapter
    await adapter.close()


@pytest.mark.contract
async def test_store_hybrid_acl_in_query_and_tenant_isolation(store: Store) -> None:
    col_a = await store.ensure_collection("tenant-a", "docs")
    col_b = await store.ensure_collection("tenant-b", "docs")

    doc_hr = DocumentRecord(
        document_id="doc-hr",
        tenant_id="tenant-a",
        collection_id="docs",
        generation_id=col_a.active_generation_id,
        source_uri="hr/salaries.md",
        display_name="Salaries 2026",
        content_hash="h1",
        acl=ACL(visibility="restricted", allowed_roles=["hr"]),
    )
    chunk_hr = ChunkRecord(
        chunk_id="chunk-hr-1",
        tenant_id="tenant-a",
        collection_id="docs",
        generation_id=col_a.active_generation_id,
        document_id="doc-hr",
        position=0,
        text="Executive compensation and salary bands for 2026.",
        display_name="Salaries 2026",
        metadata={"dept": "hr"},
        acl=doc_hr.acl,
        embedding=_unit_vec(0),
    )

    doc_eng = DocumentRecord(
        document_id="doc-eng",
        tenant_id="tenant-a",
        collection_id="docs",
        generation_id=col_a.active_generation_id,
        source_uri="eng/runbook.md",
        display_name="Deployment Runbook",
        content_hash="h2",
        acl=ACL(visibility="public"),
    )
    chunk_eng = ChunkRecord(
        chunk_id="chunk-eng-1",
        tenant_id="tenant-a",
        collection_id="docs",
        generation_id=col_a.active_generation_id,
        document_id="doc-eng",
        position=0,
        text="Deployment runbook and compensation retry backoff policy.",
        display_name="Deployment Runbook",
        metadata={"dept": "eng"},
        acl=doc_eng.acl,
        embedding=_unit_vec(0),
    )

    doc_other_tenant = DocumentRecord(
        document_id="doc-b",
        tenant_id="tenant-b",
        collection_id="docs",
        generation_id=col_b.active_generation_id,
        source_uri="b/secret.md",
        display_name="Tenant B Secret",
        content_hash="h3",
        acl=ACL(visibility="public"),
    )
    chunk_b = ChunkRecord(
        chunk_id="chunk-b-1",
        tenant_id="tenant-b",
        collection_id="docs",
        generation_id=col_b.active_generation_id,
        document_id="doc-b",
        position=0,
        text="Tenant B compensation secret data.",
        display_name="Tenant B Secret",
        metadata={"dept": "hr"},
        acl=doc_other_tenant.acl,
        embedding=_unit_vec(0),
    )

    await store.upsert_document_and_chunks(doc_hr, [chunk_hr])
    await store.upsert_document_and_chunks(doc_eng, [chunk_eng])
    await store.upsert_document_and_chunks(doc_other_tenant, [chunk_b])

    eng_user = Principal(tenant_id="tenant-a", user_id="u1", roles=["eng"])
    hr_user = Principal(tenant_id="tenant-a", user_id="u2", roles=["hr"])

    # Engineer must NOT see HR doc or Tenant B doc in either sparse or dense search
    sparse_eng = await store.search_sparse(
        tenant_id="tenant-a", collection_id="docs", query="compensation", principal=eng_user, top_k=10
    )
    dense_eng = await store.search_dense(
        tenant_id="tenant-a",
        collection_id="docs",
        query_embedding=_unit_vec(0),
        principal=eng_user,
        top_k=10,
    )
    assert [r.chunk.chunk_id for r in sparse_eng] == ["chunk-eng-1"]
    assert [r.chunk.chunk_id for r in dense_eng] == ["chunk-eng-1"]

    # HR user sees both public eng doc and hr doc, still never tenant-b
    dense_hr = await store.search_dense(
        tenant_id="tenant-a",
        collection_id="docs",
        query_embedding=_unit_vec(0),
        principal=hr_user,
        top_k=10,
    )
    assert {r.chunk.chunk_id for r in dense_hr} == {"chunk-eng-1", "chunk-hr-1"}

    # Metadata filtering inside query
    filtered = await store.search_dense(
        tenant_id="tenant-a",
        collection_id="docs",
        query_embedding=_unit_vec(0),
        principal=hr_user,
        top_k=10,
        metadata_filter={"dept": "hr"},
    )
    assert [r.chunk.chunk_id for r in filtered] == ["chunk-hr-1"]


@pytest.mark.contract
async def test_store_generations_swap_rollback_and_acl_update(store: Store) -> None:
    col = await store.ensure_collection("t1", "kb")
    gen1 = col.active_generation_id
    doc1 = DocumentRecord(
        document_id="d1",
        tenant_id="t1",
        collection_id="kb",
        generation_id=gen1,
        source_uri="a.md",
        display_name="A",
        content_hash="ha",
        acl=ACL(visibility="restricted", allowed_roles=["eng"]),
    )
    c1 = ChunkRecord(
        chunk_id="c1",
        tenant_id="t1",
        collection_id="kb",
        generation_id=gen1,
        document_id="d1",
        text="Generation one alpha content",
        display_name="A",
        acl=doc1.acl,
        embedding=_unit_vec(1),
    )
    await store.upsert_document_and_chunks(doc1, [c1])
    v1 = (await store.get_collection("t1", "kb")).version_fingerprint

    # Update ACL without re-embedding -> eng loses access, finance gains access, version changes
    updated = await store.update_document_acl(
        "t1", "kb", "d1", ACL(visibility="restricted", allowed_roles=["finance"]).model_dump()
    )
    assert updated is True
    v2 = (await store.get_collection("t1", "kb")).version_fingerprint
    assert v2 != v1

    eng = Principal(tenant_id="t1", user_id="u1", roles=["eng"])
    fin = Principal(tenant_id="t1", user_id="u2", roles=["finance"])
    assert await store.search_sparse(tenant_id="t1", collection_id="kb", query="alpha", principal=eng) == []
    assert len(await store.search_sparse(tenant_id="t1", collection_id="kb", query="alpha", principal=fin)) == 1

    # Build gen2 and activate atomically, then rollback to gen1
    gen2_obj = await store.create_generation("t1", "kb")
    doc2 = DocumentRecord(
        document_id="d2",
        tenant_id="t1",
        collection_id="kb",
        generation_id=gen2_obj.generation_id,
        source_uri="b.md",
        display_name="B",
        content_hash="hb",
        acl=ACL(visibility="public"),
    )
    c2 = ChunkRecord(
        chunk_id="c2",
        tenant_id="t1",
        collection_id="kb",
        generation_id=gen2_obj.generation_id,
        document_id="d2",
        text="Generation two beta content",
        display_name="B",
        acl=doc2.acl,
        embedding=_unit_vec(2),
    )
    await store.upsert_document_and_chunks(doc2, [c2], generation_id=gen2_obj.generation_id)

    # Before swap, active generation is still gen1
    assert len(await store.search_sparse(tenant_id="t1", collection_id="kb", query="beta", principal=eng)) == 0

    col_after = await store.activate_generation("t1", "kb", gen2_obj.generation_id)
    assert col_after.active_generation_id == gen2_obj.generation_id
    assert len(await store.search_sparse(tenant_id="t1", collection_id="kb", query="beta", principal=eng)) == 1

    col_rolled = await store.rollback_generation("t1", "kb", gen1)
    assert col_rolled.active_generation_id == gen1
    assert len(await store.search_sparse(tenant_id="t1", collection_id="kb", query="beta", principal=eng)) == 0
    assert len(await store.search_sparse(tenant_id="t1", collection_id="kb", query="alpha", principal=fin)) == 1


@pytest.mark.contract
async def test_store_deletions_by_document_source_and_owner(store: Store) -> None:
    col = await store.ensure_collection("t1", "kb")
    gen = col.active_generation_id
    for idx, (doc_id, src, owner) in enumerate(
        [
            ("d1", "src/a.txt", "u1"),
            ("d2", "src/a.txt", "u2"),
            ("d3", "src/b.txt", "u1"),
        ]
    ):
        doc = DocumentRecord(
            document_id=doc_id,
            tenant_id="t1",
            collection_id="kb",
            generation_id=gen,
            source_uri=src,
            display_name=doc_id,
            content_hash=f"h{idx}",
            acl=ACL(visibility="public", owner_id=owner),
        )
        chunk = ChunkRecord(
            chunk_id=f"c{idx}",
            tenant_id="t1",
            collection_id="kb",
            generation_id=gen,
            document_id=doc_id,
            text=f"token{idx} commonword",
            display_name=doc_id,
            acl=doc.acl,
            embedding=_unit_vec(idx),
        )
        await store.upsert_document_and_chunks(doc, [chunk])

    assert await store.delete_by_source("t1", "kb", "src/a.txt") == 2
    assert await store.delete_by_owner("t1", "kb", "u1") == 1
    assert await store.list_documents("t1", "kb") == []
