"""Context builder: parent/sibling expansion, dedupe, token budget, and source shielding."""

from __future__ import annotations

from dataclasses import dataclass, field

from anchor.core.interfaces import Store
from anchor.core.models import Citation, Principal, ScoredChunk


@dataclass
class BuiltContext:
    """Grounded, source-shielded context ready for prompt construction."""

    formatted_context: str
    citations: list[Citation] = field(default_factory=list)
    used_chunk_ids: list[str] = field(default_factory=list)
    estimated_tokens: int = 0
    evidence: dict[str, str] = field(default_factory=dict)


class ContextBuilder:
    """Assembles bounded, deduplicated, source-shielded context with optional parent/sibling expansion."""

    def __init__(
        self,
        *,
        store: Store,
        token_budget: int = 3500,
        expand_parents: bool = True,
        expand_siblings: bool = False,
        shield_sources: bool = True,
    ) -> None:
        self.store = store
        self.token_budget = token_budget
        self.expand_parents = expand_parents
        self.expand_siblings = expand_siblings
        self.shield_sources = shield_sources

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        return max(1, len(text) // 4)

    async def build(
        self,
        *,
        tenant_id: str,
        collection_id: str,
        principal: Principal,
        scored_chunks: list[ScoredChunk],
        require_acl: bool = True,
    ) -> BuiltContext:
        if not scored_chunks:
            return BuiltContext(formatted_context="", citations=[], used_chunk_ids=[], estimated_tokens=0)

        # Fetch parent chunks when parent-child indexing was used
        parent_ids = list(
            dict.fromkeys(sc.chunk.parent_id for sc in scored_chunks if sc.chunk.parent_id)
        )
        parent_map = {}
        if self.expand_parents and parent_ids:
            parents = await self.store.get_chunks_by_ids(
                tenant_id, collection_id, parent_ids, principal, require_acl=require_acl,
                generation_id=scored_chunks[0].chunk.generation_id,
            )
            parent_map = {p.chunk_id: p for p in parents}

        evidence: dict[str, str] = {}
        blocks: list[str] = []
        citations: list[Citation] = []
        used_chunk_ids: list[str] = []
        seen_context_keys: set[str] = set()
        tokens_used = 0
        doc_num = 0

        for sc in scored_chunks:
            chunk = sc.chunk
            parent = parent_map.get(chunk.parent_id or "") if chunk.parent_id else None
            dedupe_key = parent.chunk_id if parent is not None else chunk.chunk_id
            if dedupe_key in seen_context_keys:
                continue
            seen_context_keys.add(dedupe_key)

            body_text = parent.text if parent is not None else chunk.text

            if self.expand_siblings and parent is None:
                siblings = await self.store.get_sibling_chunks(
                    tenant_id,
                    collection_id,
                    chunk.document_id,
                    chunk.generation_id,
                    [chunk.position - 1, chunk.position, chunk.position + 1],
                    principal,
                    require_acl=require_acl,
                )
                if siblings:
                    body_text = "\n".join(s.text for s in siblings)

            doc_num += 1
            ref_id = f"Document {doc_num}"
            header_parts = [ref_id]
            if not self.shield_sources:
                header_parts.append(chunk.display_name)
            if chunk.section_path:
                header_parts.append(f"Section: {chunk.section_path}")
            if chunk.page is not None:
                header_parts.append(f"Page {chunk.page}")

            header = "[" + " | ".join(header_parts) + "]\n"
            remaining = self.token_budget - tokens_used - self._estimate_tokens(header)
            if remaining < 32:
                doc_num -= 1
                continue
            if self._estimate_tokens(body_text) > remaining:
                # Truncate an oversized block (large parent / intact table) to the remaining budget.
                body_text = body_text[: remaining * 4].rstrip() + " …"
            block = header + body_text
            est = self._estimate_tokens(block)

            evidence[ref_id] = body_text
            blocks.append(block)
            tokens_used += est
            used_chunk_ids.append(chunk.chunk_id)
            citations.append(
                Citation(
                    ref_id=ref_id,
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    display_name=chunk.display_name,
                    public_url=chunk.public_url,
                    page=chunk.page,
                    section_path=chunk.section_path,
                    excerpt=body_text[:280],
                    calibrated_score=sc.calibrated_score,
                )
            )

        return BuiltContext(
            formatted_context="\n\n---\n\n".join(blocks),
            citations=citations,
            used_chunk_ids=used_chunk_ids,
            estimated_tokens=tokens_used,
            evidence=evidence,
        )
