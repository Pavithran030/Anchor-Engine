"""Optional cost-capped, content-hash-cached chunk contextualization."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Set

from anchor.core.interfaces import LLMProvider
from anchor.core.models import ChunkRecord

logger = logging.getLogger("anchor.ingest.contextualizer")

class ChunkContextualizer:
    """Prepends situating document/section context to chunks with caching and cost caps."""

    def __init__(self, *, llm: LLMProvider | None = None, max_chunks_per_doc: int = 50) -> None:
        self.llm = llm
        self.max_chunks_per_doc = max_chunks_per_doc


    async def contextualize(
        self,
        chunks: list[ChunkRecord],
        *,
        document_title: str,
        doc_gist: str = "",
        allowed_policies: Set[str] | None = None,
    ) -> list[ChunkRecord]:
        cache: dict[str, str] = {}
        budget_used = 0
        for chunk in chunks:
            if chunk.is_parent:
                continue
            cache_key = hashlib.sha256(
                f"{document_title}|{chunk.section_path}|{chunk.text}".encode()
            ).hexdigest()
            if cache_key in cache:
                chunk.contextualized_text = cache[cache_key]
                continue

            if budget_used >= self.max_chunks_per_doc:
                break

            prefix_parts = [f"Document: {document_title}"]
            if chunk.section_path:
                prefix_parts.append(f"Section: {chunk.section_path}")
            if (self.llm is not None and self.llm.is_configured()
                    and (allowed_policies is None or self.llm.policy in allowed_policies)):
                try:
                    summary = await self.llm.generate(
                        [
                            {
                                "role": "system",
                                "content": "Write one concise sentence situating this excerpt within the document.",
                            },
                            {
                                "role": "user",
                                "content": f"Title: {document_title}\nGist: {doc_gist[:300]}\nChunk: {chunk.text[:600]}",
                            },
                        ],
                        max_tokens=64,
                        timeout_s=10.0,
                    )
                    if summary.strip():
                        prefix_parts.append(summary.strip())
                except Exception:
                    logger.debug("LLM contextualization failed; using heuristic prefix", exc_info=True)
            elif doc_gist:
                prefix_parts.append(f"Context: {doc_gist[:140]}")

            contextualized = "[" + " | ".join(prefix_parts) + "]\n" + chunk.text
            cache[cache_key] = contextualized
            chunk.contextualized_text = contextualized
            budget_used += 1

        return chunks
