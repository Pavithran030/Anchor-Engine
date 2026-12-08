"""Unit tests for RRF fusion, reranker calibration, parallel retrieval, and context builder."""

from __future__ import annotations

import pytest

from anchor.core.models import ACL, ChunkRecord, DocumentRecord, Principal, ScoredChunk
from anchor.retrieve.context import ContextBuilder
from anchor.retrieve.embedders import HashDenseEmbedder
from anchor.retrieve.hybrid import HybridRetriever, reciprocal_rank_fusion
from anchor.retrieve.rerankers import LexicalCrossEncoderReranker
from anchor.store.memory import InMemoryStore


def _chunk(cid: str, text: str, pos: int = 0, parent_id: str | None = None, is_parent: bool = False) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=cid,
        tenant_id="t1",
        collection_id="kb",
        generation_id="gen1",
        document_id="doc1",
        position=pos,
        parent_id=parent_id,
        is_parent=is_parent,
        text=text,
        display_name="Architecture Guide",
        acl=ACL(visibility="public"),
    )


@pytest.mark.unit
def test_reciprocal_rank_fusion_deterministic_tie_break() -> None:
    c_a = ScoredChunk(chunk=_chunk("chunk_a", "A"), dense_rank=1, dense_score=0.9)
    c_b = ScoredChunk(chunk=_chunk("chunk_b", "B"), sparse_rank=1, sparse_score=5.0)
    c_both = ScoredChunk(chunk=_chunk("chunk_c", "C"), dense_rank=2, dense_score=0.8)
    c_both_s = ScoredChunk(chunk=_chunk("chunk_c", "C"), sparse_rank=2, sparse_score=4.0)

    fused = reciprocal_rank_fusion([[c_a, c_both], [c_b, c_both_s]], k=60)
    assert fused[0].chunk.chunk_id == "chunk_c"
    # c_a and c_b tie at 1/(60+1), must break deterministically by chunk_id
    assert [r.chunk.chunk_id for r in fused[1:]] == ["chunk_a", "chunk_b"]


@pytest.mark.unit
async def test_reranker_calibration_and_hybrid_context_builder_parent_expansion() -> None:
    store = InMemoryStore()
    await store.initialize()
    embedder = HashDenseEmbedder(dimension=64)
    col = await store.ensure_collection("t1", "kb")

    parent_txt = "Parent full section: Anchor uses RRF k=60 followed by calibrated cross-encoder reranking."
    child1_txt = "Anchor uses RRF k=60."
    child2_txt = "Followed by calibrated cross-encoder reranking."

    parent_c = _chunk("p1", parent_txt, pos=0, is_parent=True)
    c1 = _chunk("c1", child1_txt, pos=0, parent_id="p1")
    c2 = _chunk("c2", child2_txt, pos=1, parent_id="p1")
    c1.embedding = await embedder.embed_query(child1_txt)
    c2.embedding = await embedder.embed_query(child2_txt)

    doc = DocumentRecord(
        document_id="doc1",
        tenant_id="t1",
        collection_id="kb",
        generation_id=col.active_generation_id,
        source_uri="/secret/local/path/arch.md",
        display_name="Architecture Guide",
        content_hash="h1",
        acl=ACL(visibility="public"),
    )
    await store.upsert_document_and_chunks(doc, [parent_c, c1, c2])

    reranker = LexicalCrossEncoderReranker()
    retriever = HybridRetriever(store=store, embedder=embedder, reranker=reranker)
    principal = Principal(tenant_id="t1", user_id="u1")

    results = await retriever.retrieve_and_rerank(
        tenant_id="t1",
        collection_id="kb",
        query="RRF k=60 cross-encoder reranking",
        principal=principal,
        candidates_per_arm=10,
        top_k=3,
    )
    assert len(results) >= 1
    assert 0.0 <= (results[0].calibrated_score or 0.0) <= 1.0

    ctx_builder = ContextBuilder(store=store, token_budget=1000, expand_parents=True)
    built = await ctx_builder.build(
        tenant_id="t1",
        collection_id="kb",
        principal=principal,
        scored_chunks=results,
    )
    assert "Document 1" in built.formatted_context
    assert "/secret/local/path" not in built.formatted_context
    assert "Parent full section" in built.formatted_context
    assert len(built.citations) == 1  # parent deduplicated children sharing same parent!
