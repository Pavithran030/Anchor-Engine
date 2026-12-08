"""Unit and property tests for streaming <think> sanitization and balanced-brace JSON extraction."""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from anchor.control.grader import extract_json_object
from anchor.generate.sanitizer import StreamingThinkSanitizer, strip_reasoning_tags


@pytest.mark.unit
def test_strip_reasoning_tags_buffered() -> None:
    raw = "<think>internal chain of thought</think>\nFinal grounded answer [Document 1]."
    assert strip_reasoning_tags(raw) == "Final grounded answer [Document 1]."


@pytest.mark.unit
@given(
    prefix=st.text(alphabet=st.characters(blacklist_characters="<>"), max_size=40),
    thought=st.text(alphabet=st.characters(blacklist_characters="<>"), max_size=40),
    suffix=st.text(alphabet=st.characters(blacklist_characters="<>"), max_size=40),
    split_points=st.lists(st.integers(min_value=1, max_value=15), min_size=1, max_size=10),
)
def test_streaming_think_sanitizer_handles_arbitrary_token_splits(
    prefix: str, thought: str, suffix: str, split_points: list[int]
) -> None:
    full = f"{prefix}<think>{thought}</think>{suffix}"
    expected = f"{prefix}{suffix}"

    # Slice into arbitrary chunk lengths
    chunks: list[str] = []
    idx = 0
    step_idx = 0
    while idx < len(full):
        step = split_points[step_idx % len(split_points)]
        chunks.append(full[idx : idx + step])
        idx += step
        step_idx += 1

    sanitizer = StreamingThinkSanitizer()
    out_parts = [sanitizer.feed(ch) for ch in chunks]
    out_parts.append(sanitizer.flush())
    assert "".join(out_parts) == expected


@pytest.mark.unit
def test_extract_json_object_from_noisy_markdown_llm_output() -> None:
    noisy = (
        "Sure! Here is my grading result:\n```json\n"
        '{"grades": [{"chunk_index": 0, "relevant": true, "reason": "exact match {ok}"}]}\n'
        "```\nHope that helps."
    )
    parsed = extract_json_object(noisy)
    assert parsed["grades"][0]["relevant"] is True
