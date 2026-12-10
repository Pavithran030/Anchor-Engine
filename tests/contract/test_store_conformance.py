"""Contract conformance tests shared across Store adapters (InMemoryStore & EmbeddedStore)."""

from __future__ import annotations

import asyncio
import os
import uuid
from pathlib import Path

import pytest

from anchor.core.config import PipelineConfig
from anchor.core.errors import DocumentConflictError, GenerationNotFoundError
from anchor.core.interfaces import Store
from anchor.core.models import ACL, ChunkRecord, DocumentInput, DocumentRecord, Principal
from anchor.ingest.pipeline import IngestionPipeline
from anchor.retrieve.embedders import HashDenseEmbedder
from anchor.store.embedded import EmbeddedStore
from anchor.store.memory import InMemoryStore


def _unit_vec(index: int, dim: int = 8) -> list[float]:
    vec = [0.0] * dim
    vec[index % dim] = 1.0
    return vec


@pytest.mark.contract
async def test_store_rejects_competing_creates_and_stale_document_writes(store: Store) -> None:
    collection = await store.ensure_collection("revisions", "docs")
    scope = dict(tenant_id="revisions", collection_id="docs", generation_id=collection.active_generation_id,
                 document_id="record")
    doc = DocumentRecord(**scope, source_uri="record.txt", display_name="Record", content_hash="first", acl=ACL(owner_id="alice"))
    chunk = ChunkRecord(**scope, chunk_id="chunk", text="First revision.", embedding=_unit_vec(1), acl=doc.acl)
    results = await asyncio.gather(
        store.upsert_document_and_chunks(doc, [chunk], expected_owner="alice", expected_revision="absent"),
        store.upsert_document_and_chunks(doc, [chunk], expected_owner="alice", expected_revision="absent"),
        return_exceptions=True,
    )
    assert sum(isinstance(result, DocumentConflictError) for result in results) == 1
    assert results.count((1, 0)) == 1
    saved = await store.get_document("revisions", "docs", "record")
    assert saved is not None
    stale = saved.revision
    await store.update_document_acl("revisions", "docs", "record", ACL(owner_id="alice", visibility="private").model_dump(),
                                    expected_owner="alice", expected_revision=stale)
    with pytest.raises(DocumentConflictError):
        await store.upsert_document_and_chunks(doc, [chunk], expected_owner="alice", expected_revision=stale)
    with pytest.raises(DocumentConflictError):
        await store.delete_document("revisions", "docs", "record", expected_owner="alice", expected_revision=stale)
    with pytest.raises(DocumentConflictError):
        await store.update_document_acl("revisions", "docs", "record", ACL(owner_id="alice").model_dump(),
                                        expected_owner="alice", expected_revision=stale)
    updated = await store.get_document("revisions", "docs", "record")
    assert updated is not None and updated.acl.visibility == "private"


@pytest.mark.contract
async def test_qdrant_replays_vector_writes_after_restart_and_remote_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    qdrant = pytest.importorskip("qdrant_client")
    from anchor.store.qdrant import QdrantStore

    client_class = qdrant.AsyncQdrantClient
    vector_path = tmp_path / "vectors"
    sqlite_path = tmp_path / "records.db"
    interrupt_creation = False

    def new_store() -> QdrantStore:
        return QdrantStore(sqlite_path, embedding_dim=8)

    async def unavailable(*args: object, **kwargs: object) -> None:
        raise OSError("Vector service unavailable")

    def local_client(**_: object) -> object:
        client = client_class(path=str(vector_path))
        if interrupt_creation:
            monkeypatch.setattr(client, "create_payload_index", unavailable)
        return client

    monkeypatch.setattr(qdrant, "AsyncQdrantClient", local_client)

    store = new_store()
    try:
        await store.initialize()
        collection = await store.ensure_collection("replay", "docs")
        scope = dict(tenant_id="replay", collection_id="docs", generation_id=collection.active_generation_id,
                     document_id="record")
        doc = DocumentRecord(**scope, source_uri="record.txt", display_name="Record", content_hash="revision")
        chunk = ChunkRecord(**scope, chunk_id="chunk", text="Searchable content", embedding=_unit_vec(1),
                            acl=doc.acl)
        monkeypatch.setattr(store._client, "upsert", unavailable)
        with pytest.raises(OSError):
            await store.upsert_document_and_chunks(doc, [chunk])
        assert await store.get_document("replay", "docs", "record") is not None
        await store.close()

        store = new_store()
        await store.initialize()
        assert (await store._client.count(store.qdrant_collection, exact=True)).count == 1
        await store._client.delete_collection(store.qdrant_collection)
        await store.close()

        interrupt_creation = True
        store = new_store()
        with pytest.raises(OSError):
            await store.initialize()
        await store.close()
        interrupt_creation = False

        store = new_store()
        await store.initialize()
        assert (await store._client.count(store.qdrant_collection, exact=True)).count == 1
        monkeypatch.setattr(store._client, "delete", unavailable)
        with pytest.raises(OSError):
            await store.delete_document("replay", "docs", "record")
        assert await store.get_document("replay", "docs", "record") is None
        assert (await store._client.count(store.qdrant_collection, exact=True)).count == 1
        await store.close()

        store = new_store()
        await store.initialize()
        assert (await store._client.count(store.qdrant_collection, exact=True)).count == 0
    finally:
        await store.close()


@pytest.mark.contract
@pytest.mark.parametrize("cancel_rebuild", [False, True], ids=["active-write", "cancel"])
async def test_reindex_preserves_active_generation_on_conflict_or_cancel(
    store: Store, cancel_rebuild: bool,
) -> None:
    ready = asyncio.Event()
    resume = asyncio.Event()

    class PausedEmbedder(HashDenseEmbedder):
        async def embed_documents(self, texts: list[str]) -> list[list[float]]:
            if texts == ["Pause the rebuild here."]:
                ready.set()
                await resume.wait()
            return await super().embed_documents(texts)

    pipeline = IngestionPipeline(store=store, embedder=PausedEmbedder(dimension=8), config=PipelineConfig())

    def document(name: str, text: str) -> DocumentInput:
        return DocumentInput(
            tenant_id="rebuild", collection_id="docs", source_uri=f"{name}.txt",
            display_name=f"{name}.txt", document_id=name, content=text,
        )

    original = await pipeline.ingest_document(document("original", "Original index content."))
    rebuild = asyncio.create_task(pipeline.reindex_collection("rebuild", "docs", [
        document("first", "This record is written before the pause."),
        document("second", "Pause the rebuild here."),
    ]))
    try:
        async with asyncio.timeout(5):
            await ready.wait()
        if cancel_rebuild:
            rebuild.cancel()
            with pytest.raises(asyncio.CancelledError):
                await rebuild
        else:
            await pipeline.ingest_document(document("concurrent", "A concurrent write to the active generation."))
            resume.set()
            with pytest.raises(GenerationNotFoundError, match="Collection changed during reindex"):
                await rebuild
    finally:
        if not rebuild.done():
            rebuild.cancel()
            await asyncio.gather(rebuild, return_exceptions=True)

    collection = await store.get_collection("rebuild", "docs")
    assert collection is not None and collection.active_generation_id == original.generation_id
    assert await store.get_document("rebuild", "docs", "original") is not None
    assert (await store.get_document("rebuild", "docs", "concurrent") is not None) is not cancel_rebuild
    failed = [gen for gen in await store.list_generations("rebuild", "docs") if gen.status == "failed"]
    assert len(failed) == 1 and failed[0].chunk_count >= 1
    with pytest.raises(GenerationNotFoundError):
        await store.rollback_generation("rebuild", "docs", failed[0].generation_id)
    await store.purge_generations("rebuild", "docs", keep_retired=0)
    assert len(await store.list_generations("rebuild", "docs")) == 1
    new_generation = await pipeline.reindex_collection("rebuild", "docs", [
        document("replacement", "A complete replacement index."),
    ])
    active = await store.get_collection("rebuild", "docs")
    assert active is not None and active.active_generation_id == new_generation
    assert await store.get_document("rebuild", "docs", "replacement") is not None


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
        import psycopg
        from psycopg import sql
        from psycopg.conninfo import make_conninfo

        from anchor.store.postgres import PostgresPgvectorStore

        schema = "anchor_test_" + uuid.uuid4().hex
        async with await psycopg.AsyncConnection.connect(dsn, autocommit=True) as admin:
            await admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
            try:
                require_pgvector = os.environ.get("ANCHOR_TEST_REQUIRE_PGVECTOR") == "1"
                adapter = PostgresPgvectorStore(
                    make_conninfo(dsn, options=f"-csearch_path={schema},public"),
                    embedding_dim=8,
                    use_pgvector=True if require_pgvector else None,
                )
                try:
                    await adapter.initialize()
                    yield adapter
                finally:
                    await adapter.close()
            finally:
                await admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))
        return
    await adapter.initialize()
    try:
        yield adapter
    finally:
        try:
            if request.param == "qdrant":
                await adapter._client.delete_collection(adapter.qdrant_collection)
        finally:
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


@pytest.mark.contract
async def test_reingest_revocation_and_owner_checks_survive_rollback(store: Store) -> None:
    from anchor.core.errors import AuthorizationError

    col = await store.ensure_collection("tenant", "docs")
    first = col.active_generation_id
    doc = DocumentRecord(tenant_id="tenant", collection_id="docs", generation_id=first,
                         document_id="record", source_uri="test.md", display_name="Test", content_hash="one",
                         acl=ACL(visibility="public", owner_id="alice"))
    chunk = ChunkRecord(tenant_id="tenant", collection_id="docs", generation_id=first, chunk_id="piece",
                        document_id="record", display_name="Test", text="sample", embedding=_unit_vec(1), acl=doc.acl)
    await store.upsert_document_and_chunks(doc, [chunk], expected_owner="alice")
    with pytest.raises(AuthorizationError):
        await store.upsert_document_and_chunks(doc, [chunk], expected_owner="bob")
    gen = await store.create_generation("tenant", "docs")
    private = ACL(visibility="private", owner_id="alice")
    await store.upsert_document_and_chunks(doc.model_copy(update={"acl": private}),
                                           [chunk.model_copy(update={"acl": private})],
                                           generation_id=gen.generation_id)
    await store.activate_generation("tenant", "docs", gen.generation_id)
    with pytest.raises(AuthorizationError):
        await store.delete_document("tenant", "docs", "record", expected_owner="bob")
    with pytest.raises(AuthorizationError):
        await store.update_document_acl("tenant", "docs", "record", doc.acl.model_dump(), expected_owner="bob")
    await store.rollback_generation("tenant", "docs", first)
    principal = Principal(tenant_id="tenant", user_id="bob")
    assert not await store.search_dense(tenant_id="tenant", collection_id="docs", query_embedding=_unit_vec(1),
                                        principal=principal)
    assert not await store.search_sparse(tenant_id="tenant", collection_id="docs", query="sample", principal=principal)


@pytest.mark.contract
async def test_metadata_scalar_types_and_literal_keys(store: Store) -> None:
    col = await store.ensure_collection("tenant", "docs")
    scope = dict(tenant_id="tenant", collection_id="docs", generation_id=col.active_generation_id,
                 document_id="doc", display_name="Record", acl=ACL(visibility="public"))
    doc = DocumentRecord(**scope, source_uri="sample.md", content_hash="one")
    chunk = ChunkRecord(**scope, chunk_id="sample", text="needle", embedding=_unit_vec(1),
                        metadata={"a.b": 2.5, "a": {"b": 8}, "bool": True, "empty": None})
    await store.upsert_document_and_chunks(doc, [chunk])
    for flt, matches in [({"a.b": [2.5, "other"]}, True), ({"a.b": 8}, False), ({"empty": None}, True),
                         ({"absent": None}, False), ({"bool": 1}, False), ({"bool": True}, True)]:
        args = dict(tenant_id="tenant", collection_id="docs", principal=Principal(tenant_id="tenant", user_id="a"),
                    metadata_filter=flt)
        assert bool(await store.search_dense(**args, query_embedding=_unit_vec(1))) is matches
        assert bool(await store.search_sparse(**args, query="needle")) is matches


@pytest.mark.contract
async def test_open_migrates_legacy_rollback_acl_to_active_policy(store: Store) -> None:
    import sqlite3

    from anchor.store.postgres import PostgresPgvectorStore

    db_path = getattr(store, "db_path", None)
    if db_path is None and not isinstance(store, PostgresPgvectorStore):
        pytest.skip("requires a persistent store")
    collection = await store.ensure_collection("legacy", "docs")
    old_generation = collection.active_generation_id
    old_acl = ACL(visibility="public", owner_id="alice")
    doc = DocumentRecord(tenant_id="legacy", collection_id="docs", generation_id=old_generation,
                         document_id="record", source_uri="record.md", display_name="Record",
                         content_hash="old", acl=old_acl)
    chunk = ChunkRecord(tenant_id="legacy", collection_id="docs", generation_id=old_generation,
                        document_id="record", chunk_id="legacy-chunk", text="private record data",
                        display_name="Record", acl=old_acl, embedding=_unit_vec(2))
    await store.upsert_document_and_chunks(doc, [chunk])
    new_generation = await store.create_generation("legacy", "docs")
    current_acl = ACL(visibility="private", owner_id="bob")
    await store.upsert_document_and_chunks(
        doc.model_copy(update={"generation_id": new_generation.generation_id, "acl": current_acl}),
        [chunk.model_copy(update={"generation_id": new_generation.generation_id, "acl": current_acl})],
        generation_id=new_generation.generation_id,
    )
    await store.activate_generation("legacy", "docs", new_generation.generation_id)
    if isinstance(store, PostgresPgvectorStore):
        async with store._conn() as pg_conn:
            for table in ("anchor_documents", "anchor_chunks"):
                await pg_conn.execute(
                    f"UPDATE {table} SET visibility='public',owner_id='alice' WHERE tenant_id='legacy' "
                    "AND collection_id='docs' AND generation_id=%s AND document_id='record'",
                    (old_generation,),
                )
        await store.close()
    else:
        await store.close()
        with sqlite3.connect(db_path) as sqlite_conn:
            for table in ("documents", "chunks"):
                sqlite_conn.execute(
                    f"UPDATE {table} SET visibility='public',owner_id='alice' WHERE tenant_id='legacy' "
                    "AND collection_id='docs' AND generation_id=? AND document_id='record'",
                    (old_generation,),
                )
    await store.initialize()
    migrated = await store.get_document_chunks("legacy", "docs", "record", generation_id=old_generation)
    assert [record.acl for record in migrated] == [current_acl]
    await store.rollback_generation("legacy", "docs", old_generation)
    alice = await store.search_dense(tenant_id="legacy", collection_id="docs", query_embedding=_unit_vec(2),
                                    principal=Principal(tenant_id="legacy", user_id="alice"))
    bob = await store.search_dense(tenant_id="legacy", collection_id="docs", query_embedding=_unit_vec(2),
                                  principal=Principal(tenant_id="legacy", user_id="bob"))
    assert alice == []
    assert [hit.chunk.document_id for hit in bob] == ["record"]
