"""Bounded query rewriter stripping conversational filler and isolating retrieval entities."""

from __future__ import annotations

import logging
import re

from anchor.control.grader import extract_json_object
from anchor.core.models import DataPolicy
from anchor.generate.cascade import ProviderCascade

logger = logging.getLogger("anchor.control.rewriter")

_FILLER_RE = re.compile(
    r"^(?:hey|hi|please|could\s+you|can\s+you|tell\s+me|explain|i\s+want\s+to\s+know)\s+",
    re.I,
)


class QueryRewriter:
    """Rewrites poorly matched queries for CRAG retry loops."""

    def __init__(self, *, cascade: ProviderCascade) -> None:
        self.cascade = cascade

    @staticmethod
    def deterministic_rewrite(query: str, attempt: int) -> str:
        cleaned = _FILLER_RE.sub("", query.strip()).strip(" ?.!").strip()
        tokens = [t for t in re.findall(r"[A-Za-z0-9_-]+", cleaned) if len(t) > 2]
        if attempt >= 1 and len(tokens) > 4:
            # Focus on distinctive content terms on later attempts
            return " ".join(tokens[:6])
        return cleaned or query

    async def rewrite(
        self,
        *,
        original_query: str,
        previous_queries: list[str],
        attempt: int,
        allowed_policies: list[DataPolicy] | None = None,
    ) -> tuple[str, int]:
        messages = [
            {
                "role": "system",
                "content": (
                    "Rewrite the search query to improve hybrid BM25 + semantic retrieval. "
                    "Strip conversational noise, keep exact identifiers intact, add focused keywords. "
                    'Respond with JSON ONLY: {"rewritten_query": "..."}'
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Original query: {original_query}\n"
                    f"Previous attempts: {previous_queries}\n"
                    f"Attempt number: {attempt + 1}"
                ),
            },
        ]
        try:
            raw, _ = await self.cascade.call_structured(
                messages=messages,
                allowed_policies=allowed_policies,
                max_tokens=128,
                json_mode=True,
            )
            obj = extract_json_object(raw)
            rewritten = str(obj.get("rewritten_query", "")).strip()
            if rewritten:
                return rewritten, 1
        except Exception:
            logger.debug("LLM query rewrite failed; using deterministic rewrite", exc_info=True)
        return self.deterministic_rewrite(original_query, attempt), 0
