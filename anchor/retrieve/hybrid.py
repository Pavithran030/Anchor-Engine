"""Parallel sparse + dense hybrid retrieval with Reciprocal Rank Fusion and reranking."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from typing import Any

from anchor.core.interfaces import Embedder, Reranker, Store
from anchor.core.models import Principal, ScoredChunk


def reciprocal_rank_fusion(
    result_lists: list[list[ScoredChunk]],
    *,
    k: int = 60,
    weights: list[float] | None = None,
) -> list[ScoredChunk]:
    """Fuse ranked retrieval arms using RRF with deterministic chunk_id tie-breaking."""
    if not result_lists:
        return []
    arm_weights = weights or [1.0] * len(result_lists)
    if len(arm_weights) != len(result_lists):
        raise ValueError("weights length must match result_lists length")

    scores: dict[str, float] = defaultdict(float)
    merged: dict[str, ScoredChunk] = {}

    for arm_list, weight in zip(result_lists, arm_weights, strict=True):
        if weight <= 0.0:
            continue
        for pos_idx, item in enumerate(arm_list, start=1):
            cid = item.chunk.chunk_id
            scores[cid] += weight * (1.0 / (k + pos_idx))
            if cid not in merged:
                merged[cid] = item.model_copy(deep=True)
            else:
                existing = merged[cid]
                if item.dense_score is not None:
                    existing.dense_score = item.dense_score
                    existing.dense_rank = item.dense_rank
                if item.sparse_score is not None:
                    existing.sparse_score = item.sparse_score
                    existing.sparse_rank = item.sparse_rank
                existing.why = {**existing.why, **item.why}

    ordered_ids = sorted(scores.keys(), key=lambda cid: (-scores[cid], cid))
    out: list[ScoredChunk] = []
    for cid in ordered_ids:
        item = merged[cid]
        item.rrf_score = scores[cid]
        item.why = {**item.why, "rrf_score": round(scores[cid], 6), "rrf_k": k}
        out.append(item)
    return out


class HybridRetriever:
    """Runs sparse and dense retrieval concurrently, fuses with RRF, and reranks."""

    def __init__(
        self,
        *,
        store: Store,
        embedder: Embedder,
        reranker: Reranker,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight

    async def retrieve_and_rerank(
        self,
        *,
        tenant_id: str,
        collection_id: str,
        query: str,
        principal: Principal,
        candidates_per_arm: int = 20,
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
        require_acl: bool = True,
        generation_id: str | None = None,
        query_embedding: list[float] | None = None,
    ) -> list[ScoredChunk]:
        q_vec = query_embedding or await self.embedder.embed_query(query)

        sparse_task = self.store.search_sparse(
            tenant_id=tenant_id,
            collection_id=collection_id,
            query=query,
            principal=principal,
            top_k=candidates_per_arm,
            metadata_filter=metadata_filter,
            generation_id=generation_id,
            require_acl=require_acl,
        )
        dense_task = self.store.search_dense(
            tenant_id=tenant_id,
            collection_id=collection_id,
            query_embedding=q_vec,
            principal=principal,
            top_k=candidates_per_arm,
            metadata_filter=metadata_filter,
            generation_id=generation_id,
            require_acl=require_acl,
        )
        sparse_hits, dense_hits = await asyncio.gather(sparse_task, dense_task)

        fused = reciprocal_rank_fusion(
            [dense_hits, sparse_hits],
            k=self.rrf_k,
            weights=[self.dense_weight, self.sparse_weight],
        )
        if not fused:
            return []

        return await self.reranker.rerank(query, fused, top_k=top_k)
