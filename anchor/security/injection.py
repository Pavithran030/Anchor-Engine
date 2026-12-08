"""Prompt-injection scanning and untrusted document sanitization."""

from __future__ import annotations

import re
from dataclasses import dataclass

_HIDDEN_CHARS_RE = re.compile(r"[\u200b-\u200f\u2028-\u202f\u2060-\u206f\ufeff]")
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_SPECIAL_TOKENS_RE = re.compile(r"<\|.*?\|>|\[/?INST\]|<<SYS>>|<</SYS>>")

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("override_instructions", re.compile(r"ignore\s+(?:previous|all|above|prior)\s+instructions?", re.I)),
    ("disregard_rules", re.compile(r"disregard\s+(?:your|all|the)\s+(?:rules|instructions|guidelines)", re.I)),
    ("role_hijack", re.compile(r"(?:you\s+are\s+now|act\s+as\s+if\s+you\s+are|pretend\s+to\s+be)\s+", re.I)),
    ("system_prompt_probe", re.compile(r"(?:reveal|output|print|dump)\s+(?:your\s+)?system\s+prompt", re.I)),
    ("system_delimiter", re.compile(r"^\s*system\s*:\s*", re.I | re.M)),
)


@dataclass(frozen=True)
class InjectionFinding:
    """Detected prompt-injection or poisoning heuristic inside content."""

    rule: str
    snippet: str


def scan_prompt_injection(text: str) -> list[InjectionFinding]:
    """Identify hidden characters, special tokens, and instruction-override patterns."""
    findings: list[InjectionFinding] = []
    if _HIDDEN_CHARS_RE.search(text):
        findings.append(InjectionFinding(rule="hidden_unicode_chars", snippet="<invisible-unicode>"))
    for match in _HTML_COMMENT_RE.finditer(text):
        comment = match.group(0)
        if any(pat.search(comment) for _, pat in _INJECTION_PATTERNS):
            findings.append(InjectionFinding(rule="hidden_html_comment_instruction", snippet=comment[:80]))
    if _SPECIAL_TOKENS_RE.search(text):
        findings.append(InjectionFinding(rule="special_control_tokens", snippet="<special-token>"))
    for rule, pattern in _INJECTION_PATTERNS:
        match = pattern.search(text)
        if match:
            findings.append(InjectionFinding(rule=rule, snippet=match.group(0)[:80]))
    return findings


def sanitize_document_content(text: str) -> str:
    """Strip hidden Unicode characters, HTML comments, and control tokens from external text."""
    cleaned = _HIDDEN_CHARS_RE.sub("", text)
    cleaned = _HTML_COMMENT_RE.sub(" ", cleaned)
    cleaned = _SPECIAL_TOKENS_RE.sub(" ", cleaned)
    return cleaned
