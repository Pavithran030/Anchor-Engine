"""Unit and property-based tests for deterministic chunking and parent-child hierarchies."""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from anchor.core.config import ChunkerConfig
from anchor.core.models import ACL
from anchor.ingest.chunkers import chunk_parsed_document, deterministic_chunk_id
from anchor.ingest.parsers import ParsedDocument, ParsedSegment


@pytest.mark.unit
def test_header_aware_and_parent_child_chunking_preserves_tables() -> None:
    long_prose = " ".join(f"Sentence {i} explains hybrid search calibration." for i in range(45))
    doc = ParsedDocument(
        segments=[
            ParsedSegment(text=long_prose, page=1, section_path="Guide > Retrieval", is_table=False),
            ParsedSegment(
                text="| Arm | Weight |\n|---|---|\n| Dense | 1.0 |\n| Sparse | 1.0 |",
                page=1,
                section_path="Guide > Weights",
                is_table=True,
            ),
        ],
        mime_type="text/markdown",
        parser_tier_used="markdown",
    )
    cfg = ChunkerConfig(size=300, overlap=50, parent_child=True, parent_size=1000)
    chunks = chunk_parsed_document(
        parsed_doc=doc,
        document_id="doc-1",
        tenant_id="acme",
        collection_id="kb",
        generation_id="gen-1",
        source_uri="docs/guide.md",
        display_name="Guide",
        public_url=None,
        acl=ACL(visibility="public"),
        base_metadata={"team": "search"},
        config=cfg,
    )
    parents = [c for c in chunks if c.is_parent]
    children = [c for c in chunks if not c.is_parent]
    assert len(parents) >= 1
    assert len(children) >= 3
    assert all(c.parent_id is not None for c in children)
    parent_ids = {p.chunk_id for p in parents}
    assert all(c.parent_id in parent_ids for c in children)
    # Table stays intact in one child chunk
    table_chunks = [c for c in children if "| Dense | 1.0 |" in c.text]
    assert len(table_chunks) == 1
    assert "| Sparse | 1.0 |" in table_chunks[0].text


@pytest.mark.unit
@given(
    text=st.text(min_size=1, max_size=300),
    pos=st.integers(min_value=0, max_value=100),
)
def test_deterministic_chunk_id_is_stable_and_collision_resistant(text: str, pos: int) -> None:
    id1 = deterministic_chunk_id("t1", "col1", "src/doc.md", 1, pos, text)
    id2 = deterministic_chunk_id("t1", "col1", "src/doc.md", 1, pos, text)
    id_diff_pos = deterministic_chunk_id("t1", "col1", "src/doc.md", 1, pos + 1, text)
    assert id1 == id2
    assert id1 != id_diff_pos
    assert len(id1) == 32
