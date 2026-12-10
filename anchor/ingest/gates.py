"""Ingestion quality gates: size limits, language detection, dedupe, PII, and poisoning checks."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from anchor.core.config import IngestionConfig
from anchor.core.errors import IngestionError
from anchor.ingest.parsers import ParsedDocument
from anchor.security.injection import sanitize_document_content, scan_prompt_injection
from anchor.security.pii import detect_pii, redact_pii

_EN_STOPWORDS = {"the", "is", "are", "and", "of", "to", "in", "for", "with", "that", "this"}
_WORD_RE = re.compile(r"[a-z]+")


@dataclass
class QualityGateReport:
    """Outcome summary produced by running ingestion quality gates."""

    language: str = "en"
    pii_findings: int = 0
    injection_findings: int = 0
    deduped_segments: int = 0
    warnings: list[str] = field(default_factory=list)
    display_name: str = ""


def detect_language_simple(text: str) -> str:
    """Lightweight offline language heuristic distinguishing English, CJK, Cyrillic, or other."""
    if not text:
        return "unknown"
    if any("\u4e00" <= ch <= "\u9fff" for ch in text):
        return "zh"
    if any("\u0400" <= ch <= "\u04ff" for ch in text):
        return "ru"
    words = _WORD_RE.findall(text.lower()[:2000])
    if not words:
        return "en"
    hits = sum(1 for w in words if w in _EN_STOPWORDS)
    return "en" if hits >= 2 or len(words) < 15 else "other"


def apply_quality_gates(
    parsed_doc: ParsedDocument,
    config: IngestionConfig,
    *,
    raw_size_bytes: int = 0,
    display_name: str = "",
) -> tuple[ParsedDocument, QualityGateReport]:
    """Enforce size limits, deduplicate identical segments, detect language, PII, and injections."""
    if raw_size_bytes > config.max_file_bytes:
        raise IngestionError(
            f"Document size {raw_size_bytes} bytes exceeds limit {config.max_file_bytes} bytes"
        )

    report = QualityGateReport()
    seen_hashes: set[str] = set()
    cleaned_segments = []

    def clean(text: str) -> str:
        if config.injection_mode != "off":
            inj = scan_prompt_injection(text)
            if inj:
                report.injection_findings += len(inj)
                report.warnings.extend(f"injection:{f.rule}" for f in inj)
                if config.injection_mode == "quarantine":
                    raise IngestionError(
                        f"Document blocked by injection quarantine gate ({inj[0].rule})"
                    )
                text = sanitize_document_content(text)

        if config.pii_mode != "off":
            pii = detect_pii(text)
            if pii:
                report.pii_findings += len(pii)
                report.warnings.extend(f"pii:{f.kind}" for f in pii)
                if config.pii_mode == "block":
                    raise IngestionError(f"Document blocked by PII gate ({pii[0].kind})")
                if config.pii_mode == "redact":
                    text = redact_pii(text)

        return text

    report.display_name = clean(display_name)
    for seg in parsed_doc.segments:
        text = clean(seg.text)
        seg.section_path = clean(seg.section_path)
        norm_hash = hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()
        if norm_hash in seen_hashes:
            report.deduped_segments += 1
            continue
        seen_hashes.add(norm_hash)
        seg.text = text
        cleaned_segments.append(seg)

    parsed_doc.segments = cleaned_segments
    full_sample = " ".join(s.text for s in cleaned_segments[:5])
    report.language = detect_language_simple(full_sample)
    return parsed_doc, report
