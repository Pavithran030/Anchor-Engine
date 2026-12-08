"""Output hygiene: buffered and streaming <think> reasoning-tag sanitization and exfiltration guard."""

from __future__ import annotations

import re

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)
_EXFIL_URL_RE = re.compile(r"https?://[^\s\])]+?\?(?:[^\s]*&)?(?:data|token|secret|key)=", re.I)

_OPEN_TAG = "<think>"
_CLOSE_TAG = "</think>"


def strip_reasoning_tags(text: str) -> str:
    """Remove <think>...</think> reasoning blocks from buffered model output."""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    return cleaned.strip()


def sanitize_output_text(text: str) -> tuple[str, bool]:
    """Check generated output for suspicious exfiltration URLs."""
    if _EXFIL_URL_RE.search(text):
        return _EXFIL_URL_RE.sub("[REDACTED_URL]", text), True
    return text, False


class StreamingThinkSanitizer:
    """Incremental state-machine sanitizer stripping <think>...</think> across arbitrary token chunks."""

    def __init__(self) -> None:
        self._in_think = False
        self._pending = ""

    @staticmethod
    def _longest_tag_prefix_suffix(buf: str, tag: str) -> int:
        max_len = min(len(buf), len(tag) - 1)
        lower_buf = buf.lower()
        for k in range(max_len, 0, -1):
            if lower_buf.endswith(tag[:k]):
                return k
        return 0

    def feed(self, chunk: str) -> str:
        """Process one streamed token chunk and return safe visible text."""
        if not chunk:
            return ""
        self._pending += chunk
        out: list[str] = []

        while self._pending:
            lower = self._pending.lower()
            if not self._in_think:
                idx = lower.find(_OPEN_TAG)
                if idx != -1:
                    if idx > 0:
                        out.append(self._pending[:idx])
                    self._pending = self._pending[idx + len(_OPEN_TAG) :]
                    self._in_think = True
                    continue
                hold = self._longest_tag_prefix_suffix(self._pending, _OPEN_TAG)
                if hold > 0:
                    emit_len = len(self._pending) - hold
                    if emit_len > 0:
                        out.append(self._pending[:emit_len])
                    self._pending = self._pending[emit_len:]
                else:
                    out.append(self._pending)
                    self._pending = ""
                break
            else:
                idx = lower.find(_CLOSE_TAG)
                if idx != -1:
                    self._pending = self._pending[idx + len(_CLOSE_TAG) :]
                    self._in_think = False
                    continue
                hold = self._longest_tag_prefix_suffix(self._pending, _CLOSE_TAG)
                self._pending = self._pending[len(self._pending) - hold :] if hold > 0 else ""
                break

        return "".join(out)

    def flush(self) -> str:
        """Flush remaining non-reasoning buffered text at end of stream."""
        if self._in_think:
            self._pending = ""
            return ""
        rem = self._pending
        self._pending = ""
        return rem
