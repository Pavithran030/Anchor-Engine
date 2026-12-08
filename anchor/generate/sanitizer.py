"""Output hygiene: buffered and streaming <think> reasoning-tag sanitization and exfiltration guard."""

from __future__ import annotations

import re

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)
_EXFIL_URL_RE = re.compile(
    r"https?://[^\s\])>\"']+?\?(?:[^\s\])>\"']*&)?"
    r"(?:data|token|secret|key|api_key|apikey|password|passwd|session|auth|cookie|payload|exfil)="
    r"[^\s\])>\"']*",
    re.I,
)
# Markdown images are fetched automatically by most renderers: a zero-click exfiltration channel.
_MD_IMAGE_RE = re.compile(r"!\[[^\]]{0,500}\]\([^)\s]{0,2000}(?:\s+\"[^\"]{0,200}\")?\)")
_HTML_IMG_RE = re.compile(r"<img[^>]{0,2000}>", re.I)

_OPEN_TAG = "<think>"
_CLOSE_TAG = "</think>"


def strip_reasoning_tags(text: str) -> str:
    """Remove <think>...</think> reasoning blocks from buffered model output."""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    return cleaned.strip()


def sanitize_output_text(text: str) -> tuple[str, bool]:
    """Neutralize exfiltration vectors: auto-loading images and secret-bearing URLs."""
    changed = False
    for pattern, repl in (
        (_MD_IMAGE_RE, "[image removed]"),
        (_HTML_IMG_RE, "[image removed]"),
        (_EXFIL_URL_RE, "[REDACTED_URL]"),
    ):
        if pattern.search(text):
            text = pattern.sub(repl, text)
            changed = True
    return text, changed


class StreamingOutputGuard:
    """Applies :func:`sanitize_output_text` to a token stream.

    Text is released only up to the last whitespace boundary, because URLs and markdown image
    tokens never contain unescaped whitespace; anything still open is held back until it is
    complete (or the stream ends).
    """

    _MAX_HOLD = 4096

    def __init__(self) -> None:
        self._pending = ""

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        self._pending += chunk
        cut = max(self._pending.rfind(" "), self._pending.rfind("\n"), self._pending.rfind("\t"))
        if cut < 0:
            if len(self._pending) < self._MAX_HOLD:
                return ""
            cut = len(self._pending) - 1
        ready, self._pending = self._pending[: cut + 1], self._pending[cut + 1 :]
        # Keep an unterminated markdown image/link construct buffered until it closes.
        open_idx = ready.rfind("![")
        if open_idx != -1 and ")" not in ready[open_idx:] and len(ready) - open_idx < self._MAX_HOLD:
            self._pending = ready[open_idx:] + self._pending
            ready = ready[:open_idx]
        return sanitize_output_text(ready)[0]

    def flush(self) -> str:
        rest, self._pending = self._pending, ""
        return sanitize_output_text(rest)[0]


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
