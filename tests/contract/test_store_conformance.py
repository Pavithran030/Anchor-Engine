"""Contract conformance tests shared across Store adapters (InMemoryStore & EmbeddedStore)."""

from __future__ import annotations

import os
import uuid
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


@pytest.fixture(params=["memory", "embedded", "qdrant", "postgres"])
async def store(request: pytest.FixtureRequest, tmp_path: Path) -> Store:
    if request.param == "memory":
        adapter: Store = InMemoryStore()
    elif request.param == "embedded":
        adapter = EmbeddedStore(tmp_path / "anchor_store.db")
    elif request.param == "qdrant":
        pytest.importorskip("qdrant_client")
        from anchor.store.qdrant import QdrantStore

        adapter = QdrantStore(
            tmp_path / "anchor_store.db",
            url=os.environ.get("ANCHOR_TEST_QDRANT_URL", ":memory:"),
            qdrant_collection=f"anchor_test_{uuid.uuid4().hex[:8]}",
            embedding_dim=8,
        )
    else:
        dsn = os.environ.get("ANCHOR_TEST_POSTGRES_DSN")
        if not dsn:
            pytest.skip("set ANCHOR_TEST_POSTGRES_DSN to run the PostgreSQL conformance suite")
        pytest.importorskip("psycopg")
        from anchor.store.postgres import PostgresPgvectorStore

        adapter = PostgresPgvectorStore(dsn, embedding_dim=8)
        await adapter.initialize()
        async with adapter._conn() as conn:
            for table in ("anchor_chunks", "anchor_documents", "anchor_generations", "anchor_collections"):
                await conn.execute(f"DELETE FROM {table}")
        yield adapter
        await adapter.close()
        return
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


@pytest.mark.contract
async def test_store_erasure_and_acl_apply_to_all_generations(store: Store) -> None:
    col = await store.ensure_collection("t9", "kb")
    gen1 = col.active_generation_id
    acl = ACL(visibility="public", owner_id="carol")
    doc = DocumentRecord(
        document_id="dc",
        tenant_id="t9",
        collection_id="kb",
        generation_id=gen1,
        source_uri="carol.md",
        display_name="Carol",
        content_hash="hc",
        acl=acl,
    )
    chunk = ChunkRecord(
        chunk_id="cc",
        tenant_id="t9",
        collection_id="kb",
        generation_id=gen1,
        document_id="dc",
        text="Carol penicillin allergy record",
        display_name="Carol",
        acl=acl,
        embedding=_unit_vec(3),
    )
    await store.upsert_document_and_chunks(doc, [chunk])
    gen2 = await store.create_generation("t9", "kb")
    await store.upsert_document_and_chunks(
        doc.model_copy(update={"generation_id": gen2.generation_id}),
        [chunk.model_copy(update={"generation_id": gen2.generation_id})],
        generation_id=gen2.generation_id,
    )
    await store.activate_generation("t9", "kb", gen2.generation_id)
    chunks = await store.get_document_chunks("t9", "kb", "dc")
    assert [c.chunk_id for c in chunks] == ["cc"]

    assert await store.delete_by_owner("t9", "kb", "carol") == 1
    await store.rollback_generation("t9", "kb", gen1)
    anyone = Principal(tenant_id="t9", user_id="x")
    assert await store.search_sparse(tenant_id="t9", collection_id="kb", query="penicillin", principal=anyone) == []
    assert (
        await store.search_dense(
            tenant_id="t9", collection_id="kb", query_embedding=_unit_vec(3), principal=anyone
        )
        == []
    )
    assert await store.get_document("t9", "kb", "dc") is None


@pytest.mark.contract
async def test_store_purge_generations_keeps_requested_history(store: Store) -> None:
    await store.ensure_collection("t8", "kb")
    gens = []
    for _ in range(3):
        g = await store.create_generation("t8", "kb")
        await store.activate_generation("t8", "kb", g.generation_id)
        gens.append(g.generation_id)
    purged = await store.purge_generations("t8", "kb", keep_retired=1)
    assert purged >= 2
    remaining = {g.generation_id for g in await store.list_generations("t8", "kb")}
    assert gens[-1] in remaining and gens[-2] in remaining
    assert gens[0] not in remaining


@pytest.mark.contract
async def test_store_dense_index_sees_updates_immediately(store: Store) -> None:
    col = await store.ensure_collection("t7", "kb")
    principal = Principal(tenant_id="t7", user_id="u")
    for i in range(3):
        acl = ACL(visibility="public")
        await store.upsert_document_and_chunks(
            DocumentRecord(
                document_id=f"d{i}",
                tenant_id="t7",
                collection_id="kb",
                generation_id=col.active_generation_id,
                source_uri=f"{i}.md",
                display_name=str(i),
                content_hash=str(i),
                acl=acl,
            ),
            [
                ChunkRecord(
                    chunk_id=f"c{i}",
                    tenant_id="t7",
                    collection_id="kb",
                    generation_id=col.active_generation_id,
                    document_id=f"d{i}",
                    text=f"vector doc {i}",
                    display_name=str(i),
                    acl=acl,
                    embedding=_unit_vec(i),
                )
            ],
        )
        hits = await store.search_dense(
            tenant_id="t7", collection_id="kb", query_embedding=_unit_vec(i), principal=principal, top_k=1
        )
        assert hits[0].chunk.chunk_id == f"c{i}"
    await store.delete_document("t7", "kb", "d2")
    hits = await store.search_dense(
        tenant_id="t7", collection_id="kb", query_embedding=_unit_vec(2), principal=principal, top_k=5
    )
    assert all(h.chunk.chunk_id != "c2" for h in hits)
