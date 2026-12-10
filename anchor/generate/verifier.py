"""Claim-level citation verifier mitigating unsupported hallucinations (OWASP LLM09)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from anchor.core.config import VerifyConfig
from anchor.core.models import ChunkRecord, Citation

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_CITATION_REF_RE = re.compile(r"\[Document\s+(\d+)\]")
_CONTENT_WORD_RE = re.compile(r"[^\W_]+")
_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "are",
    "was",
    "were",
    "have",
    "has",
    "had",
    "into",
    "your",
    "document",
    "based",
    "anchor",
    "uses",
    "using",
}


@dataclass
class VerificationResult:
    """Verification status and warnings for a generated answer."""

    verified: bool = True
    warnings: list[str] = field(default_factory=list)
    abstained: bool = False
    final_answer: str = ""


class ClaimCitationVerifier:
    """Checks factual sentences against their cited [Document N] evidence chunks."""

    def __init__(self, config: VerifyConfig | None = None) -> None:
        self.config = config or VerifyConfig()

    @staticmethod
    def _content_terms(text: str) -> set[str]:
        return {t for t in _CONTENT_WORD_RE.findall(text.lower()) if (len(t) >= 3 or not t.isascii() or t.isdigit()) and t not in _STOPWORDS}

    def verify(
        self,
        answer: str,
        chunks: list[ChunkRecord],
        citations: list[Citation],
        *, evidence: dict[str, str] | None = None,
    ) -> VerificationResult:
        if not answer.strip():
            # An empty generation (safety block, token budget exhausted) is never "verified".
            return VerificationResult(verified=False, warnings=["empty_answer"], final_answer=answer)
        if self.config.mode == "off":
            return VerificationResult(verified=True, final_answer=answer)

        # Build lookup from Document N -> combined supporting text (chunk + excerpt)
        ref_texts: dict[str, str] = {}
        chunk_by_id = {c.chunk_id: c for c in chunks}
        for cit in citations:
            chunk = chunk_by_id.get(cit.chunk_id)
            text = evidence.get(cit.ref_id, "") if evidence is not None else (chunk.searchable_text if chunk else cit.excerpt)
            ref_texts[cit.ref_id] = text.lower()

        all_context_terms = self._content_terms(" ".join(ref_texts.values()))
        warnings: list[str] = []

        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(answer.strip()) if s.strip()]
        for sent in sentences:
            lower = sent.lower()
            if (
                "insufficient context" in lower
                or "don't have enough" in lower
                or "extractive grounded fallback" in lower
            ):
                continue
            refs = [f"Document {num}" for num in _CITATION_REF_RE.findall(sent)]
            sent_terms = self._content_terms(_CITATION_REF_RE.sub("", sent))
            if not sent_terms:
                continue

            if not refs and citations:
                overlap_all = len(sent_terms & all_context_terms) / len(sent_terms)
                if overlap_all < 0.35:
                    warnings.append(f"Uncited or weakly supported claim: {sent[:80]}")
                continue

            cited_corpus = " ".join(ref_texts.get(r, "") for r in refs)
            if not cited_corpus:
                warnings.append(f"Citation references missing source: {sent[:80]}")
                continue
            cited_terms = self._content_terms(cited_corpus)
            overlap = len(sent_terms & cited_terms) / len(sent_terms)
            if overlap < 0.30:
                warnings.append(f"Low grounding overlap ({overlap:.2f}) for claim: {sent[:80]}")

        verified = len(warnings) == 0
        if not verified and self.config.mode == "strict" and self.config.on_unsupported in {"abstain", "regenerate"}:
            return VerificationResult(
                verified=False,
                warnings=warnings,
                abstained=True,
                final_answer=(
                    "Insufficient verified context to answer confidently without unsupported claims."
                ),
            )
        return VerificationResult(verified=verified, warnings=warnings, abstained=False, final_answer=answer)
