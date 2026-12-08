"""PII detection and redaction hooks for ingestion and answer hygiene."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class PIIFinding:
    """Detected PII span inside text."""

    kind: str
    masked_preview: str
    start: int
    end: int


_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SSN_RE = re.compile(r"\b(?!000|666|9\d{2})\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\w)")
_API_KEY_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b"
)
_CC_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")


def _luhn_valid(digits: str) -> bool:
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def detect_pii(text: str) -> list[PIIFinding]:
    """Scan text for common PII and credential patterns."""
    findings: list[PIIFinding] = []
    for kind, pattern in (
        ("api_key", _API_KEY_RE),
        ("ssn", _SSN_RE),
        ("email", _EMAIL_RE),
        ("phone", _PHONE_RE),
    ):
        for match in pattern.finditer(text):
            token = match.group(0)
            preview = token[:2] + "***" + token[-2:] if len(token) > 4 else "***"
            findings.append(PIIFinding(kind=kind, masked_preview=preview, start=match.start(), end=match.end()))

    for match in _CC_RE.finditer(text):
        digits = re.sub(r"[ -]", "", match.group(0))
        if _luhn_valid(digits):
            findings.append(
                PIIFinding(
                    kind="credit_card",
                    masked_preview="****" + digits[-4:],
                    start=match.start(),
                    end=match.end(),
                )
            )
    return findings


def redact_pii(text: str) -> str:
    """Redact detected PII and credential tokens with typed placeholders."""
    redacted = _API_KEY_RE.sub("[REDACTED_API_KEY]", text)
    redacted = _SSN_RE.sub("[REDACTED_SSN]", redacted)
    redacted = _EMAIL_RE.sub("[REDACTED_EMAIL]", redacted)
    redacted = _PHONE_RE.sub("[REDACTED_PHONE]", redacted)

    def _cc_sub(match: re.Match[str]) -> str:
        digits = re.sub(r"[ -]", "", match.group(0))
        return "[REDACTED_CARD]" if _luhn_valid(digits) else match.group(0)

    return _CC_RE.sub(_cc_sub, redacted)
