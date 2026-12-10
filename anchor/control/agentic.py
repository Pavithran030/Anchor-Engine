"""Opt-in bounded agentic retrieval runner with tool allowlist and trace replay."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from anchor.core.models import Principal, ScoredChunk
from anchor.retrieve.hybrid import HybridRetriever

_ALLOWLISTED_TOOLS = frozenset({"hybrid_search", "subquery_decompose"})


@dataclass
class AgenticTrace:
    """Step-by-step replay of opt-in agentic retrieval iterations."""

    subqueries: list[str] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


class AgenticRunner:
    """Iteratively decomposes multi-part questions within a strict step budget."""

    def __init__(self, *, retriever: HybridRetriever, max_steps: int = 4) -> None:
        self.retriever = retriever
        self.max_steps = max_steps

    @staticmethod
    def _decompose_query(query: str) -> list[str]:
        parts = [
            p.strip(" .?!")
            for p in re.split(r"\s*(?:\band\s+also\b|\bversus\b|\bvs\.?(?=\s)|;|\?)\s*", query, flags=re.I)
            if len(p.strip()) > 6
        ]
        unique: list[str] = []
        for item in [query.strip(), *parts]:
            if item and item not in unique:
                unique.append(item)
        return unique

    async def run(
        self,
        *,
        tenant_id: str,
        collection_id: str,
        query: str,
        principal: Principal,
        candidates_per_arm: int = 30,
        top_k: int = 6,
        metadata_filter: dict[str, Any] | None = None,
        require_acl: bool = True,
        generation_id: str | None = None,
    ) -> tuple[list[ScoredChunk], AgenticTrace]:
        subqueries = self._decompose_query(query)[: self.max_steps]
        trace = AgenticTrace(subqueries=subqueries)
        merged: dict[str, ScoredChunk] = {}

        for step_idx, subq in enumerate(subqueries, start=1):
            tool_name = "hybrid_search" if step_idx == 1 else "subquery_decompose"
            if tool_name not in _ALLOWLISTED_TOOLS:
                continue
            hits = await self.retriever.retrieve_and_rerank(
                tenant_id=tenant_id,
                collection_id=collection_id,
                query=subq,
                principal=principal,
                candidates_per_arm=candidates_per_arm,
                top_k=top_k,
                metadata_filter=metadata_filter,
                generation_id=generation_id,
                require_acl=require_acl,
            )
            trace.tool_calls.append({"step": step_idx, "tool": tool_name, "query": subq, "hits": len(hits)})
            for sc in hits:
                cid = sc.chunk.chunk_id
                if cid not in merged or (sc.calibrated_score or 0.0) > (merged[cid].calibrated_score or 0.0):
                    merged[cid] = sc

        ordered = sorted(
            merged.values(),
            key=lambda item: (-(item.calibrated_score or 0.0), -item.rrf_score, item.chunk.chunk_id),
        )
        return ordered[:top_k], trace
