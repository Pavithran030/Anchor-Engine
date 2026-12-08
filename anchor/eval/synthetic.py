"""Synthetic evaluation dataset generator with upfront cost estimation."""

from __future__ import annotations

import re
from typing import Any

from anchor.core.models import ChunkRecord
from anchor.eval.runner import EvalItem

_EXACT_ID_RE = re.compile(r"\b(?:ERR[-_]?\d{2,6}|CVE-\d{4}-\d{3,7}|[A-Z]{2,8}-\d{2,6})\b")


def estimate_synthetic_cost(*, num_chunks: int, questions_per_chunk: int = 1, use_llm: bool = False) -> dict[str, Any]:
    """Estimate LLM calls, tokens, and cost prior to running synthetic generation."""
    total_q = num_chunks * questions_per_chunk
    if not use_llm:
        return {
            "num_chunks": num_chunks,
            "target_questions": total_q,
            "estimated_llm_calls": 0,
            "estimated_tokens": 0,
            "estimated_usd": 0.0,
            "mode": "deterministic_offline",
        }
    est_tokens = total_q * 450
    return {
        "num_chunks": num_chunks,
        "target_questions": total_q,
        "estimated_llm_calls": total_q,
        "estimated_tokens": est_tokens,
        "estimated_usd": round(est_tokens * 0.0000005, 5),
        "mode": "llm_assisted",
    }


def generate_synthetic_eval_items(
    chunks: list[ChunkRecord],
    *,
    max_questions: int = 12,
    include_unanswerable: bool = True,
) -> list[EvalItem]:
    """Generate single-hop, exact-identifier, multi-hop, and unanswerable eval questions from chunks."""
    items: list[EvalItem] = []
    searchable = [c for c in chunks if not c.is_parent and len(c.text.strip()) >= 20]

    for idx, chunk in enumerate(searchable):
        if len(items) >= max_questions - (1 if include_unanswerable else 0):
            break
        first_sentence = chunk.text.strip().split(".")[0].strip()
        id_match = _EXACT_ID_RE.search(chunk.text)
        if id_match:
            code = id_match.group(0)
            items.append(
                EvalItem(
                    id=f"synth_id_{idx}",
                    question=f"What does {chunk.display_name} state regarding {code}?",
                    expected_answer=first_sentence,
                    relevant_doc_ids=[chunk.document_id],
                    relevant_chunk_ids=[chunk.chunk_id],
                    expected_lane="simple",
                    category="exact_identifier",
                )
            )
        else:
            words = [w for w in re.findall(r"[A-Za-z0-9_]+", first_sentence) if len(w) > 3]
            topic = " ".join(words[:5]) if words else chunk.display_name
            items.append(
                EvalItem(
                    id=f"synth_sh_{idx}",
                    question=f"What does {chunk.display_name} say about {topic}?",
                    expected_answer=first_sentence,
                    relevant_doc_ids=[chunk.document_id],
                    relevant_chunk_ids=[chunk.chunk_id],
                    expected_lane="simple",
                    category="single_hop",
                )
            )

    if len(searchable) >= 2 and len(items) < max_questions - (1 if include_unanswerable else 0):
        c1, c2 = searchable[0], searchable[1]
        items.append(
            EvalItem(
                id="synth_mh_0",
                question=f"Compare how {c1.display_name} and {c2.display_name} describe their requirements and trade-offs.",
                expected_answer=f"{c1.text[:120]} {c2.text[:120]}",
                relevant_doc_ids=list(dict.fromkeys([c1.document_id, c2.document_id])),
                relevant_chunk_ids=[c1.chunk_id, c2.chunk_id],
                expected_lane="complex",
                category="multi_hop",
            )
        )

    if include_unanswerable:
        items.append(
            EvalItem(
                id="synth_unans_0",
                question="Compare the lunar orbital refueling budget against Martian greenhouse nitrate yields.",
                expected_answer="",
                relevant_doc_ids=[],
                relevant_chunk_ids=[],
                expected_lane="complex",
                unanswerable=True,
                category="unanswerable",
            )
        )
    return items
