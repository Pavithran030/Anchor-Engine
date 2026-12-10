"""Header-aware, table-preserving, recursive prose, and parent-child chunkers with deterministic IDs."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from anchor.core.config import ChunkerConfig
from anchor.core.models import ACL, ChunkRecord
from anchor.ingest.parsers import ParsedDocument, ParsedSegment


def deterministic_chunk_id(
    tenant_id: str,
    collection_id: str,
    source_uri: str,
    page: int | None,
    position: int,
    text: str,
) -> str:
    """Compute idempotent SHA-256 chunk ID from stable source coordinates and text."""
    payload = f"{tenant_id}|{collection_id}|{source_uri}|{page if page is not None else -1}|{position}|{text}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def _recursive_split(text: str, size: int, overlap: int) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]

    separators = ["\n\n", "\n", ". ", " ", ""]

    def _split(piece: str, seps: list[str]) -> list[str]:
        if len(piece) <= size:
            return [piece] if piece.strip() else []
        sep = seps[0]
        rest_seps = seps[1:]
        if sep == "":
            step = max(1, size - overlap)
            return [piece[i : i + size].strip() for i in range(0, len(piece), step) if piece[i : i + size].strip()]

        parts = piece.split(sep)
        if len(parts) == 1 and rest_seps:
            return _split(piece, rest_seps)

        out: list[str] = []
        current: list[str] = []
        curr_len = 0
        for part in parts:
            part_len = len(part) + (len(sep) if current else 0)
            if curr_len + part_len > size and current:
                joined = sep.join(current).strip()
                if len(joined) > size and rest_seps:
                    out.extend(_split(joined, rest_seps))
                elif joined:
                    out.append(joined)

                # Build overlap tail
                tail: list[str] = []
                tail_len = 0
                for prev in reversed(current):
                    if tail_len + len(prev) <= overlap:
                        tail.insert(0, prev)
                        tail_len += len(prev) + len(sep)
                    else:
                        break
                current = tail
                curr_len = sum(len(x) for x in current) + max(0, len(current) - 1) * len(sep)

            current.append(part)
            curr_len += part_len

        if current:
            joined = sep.join(current).strip()
            if len(joined) > size and rest_seps:
                out.extend(_split(joined, rest_seps))
            elif joined:
                out.append(joined)
        return out

    return _split(text, separators)


def _segment_to_pieces(segment: ParsedSegment, size: int, overlap: int) -> list[str]:
    if segment.is_table and len(segment.text) <= size * 2:
        return [segment.text.strip()]
    return _recursive_split(segment.text, size, overlap)


def chunk_parsed_document(
    *,
    parsed_doc: ParsedDocument,
    document_id: str,
    tenant_id: str,
    collection_id: str,
    generation_id: str,
    source_uri: str,
    display_name: str,
    public_url: str | None,
    acl: ACL,
    base_metadata: dict[str, Any],
    config: ChunkerConfig,
    language: str = "en",
) -> list[ChunkRecord]:
    """Chunk a ParsedDocument into deterministic child (and optional parent) ChunkRecords."""
    chunks: list[ChunkRecord] = []
    source_key = json.dumps([document_id, source_uri], ensure_ascii=False)
    child_pos = 0
    parent_pos = 0

    if not config.parent_child:
        for seg in parsed_doc.segments:
            for piece in _segment_to_pieces(seg, config.size, config.overlap):
                cid = deterministic_chunk_id(
                    tenant_id, collection_id, source_key, seg.page, child_pos, piece
                )
                shash = hashlib.sha256(piece.encode("utf-8")).hexdigest()[:24]
                meta = {**base_metadata, **seg.metadata, "is_table": seg.is_table}
                chunks.append(
                    ChunkRecord(
                        chunk_id=cid,
                        tenant_id=tenant_id,
                        collection_id=collection_id,
                        generation_id=generation_id,
                        document_id=document_id,
                        parent_id=None,
                        position=child_pos,
                        page=seg.page,
                        section_path=seg.section_path,
                        text=piece,
                        display_name=display_name,
                        public_url=public_url,
                        source_hash=shash,
                        language=language,
                        is_parent=False,
                        metadata=meta,
                        acl=acl,
                    )
                )
                child_pos += 1
        return chunks

    # Parent-child chunking: larger parent blocks, smaller searchable child chunks
    for seg in parsed_doc.segments:
        parent_pieces = (
            [seg.text.strip()]
            if (seg.is_table and len(seg.text) <= config.parent_size * 2)
            else _recursive_split(seg.text, config.parent_size, min(config.overlap * 2, config.parent_size // 4))
        )
        for p_piece in parent_pieces:
            p_id = deterministic_chunk_id(
                tenant_id, collection_id, f"{source_key}#parent", seg.page, parent_pos, p_piece
            )
            p_hash = hashlib.sha256(p_piece.encode("utf-8")).hexdigest()[:24]
            meta = {**base_metadata, **seg.metadata, "is_table": seg.is_table}
            chunks.append(
                ChunkRecord(
                    chunk_id=p_id,
                    tenant_id=tenant_id,
                    collection_id=collection_id,
                    generation_id=generation_id,
                    document_id=document_id,
                    parent_id=None,
                    position=parent_pos,
                    page=seg.page,
                    section_path=seg.section_path,
                    text=p_piece,
                    display_name=display_name,
                    public_url=public_url,
                    source_hash=p_hash,
                    language=language,
                    is_parent=True,
                    metadata=meta,
                    acl=acl,
                )
            )
            parent_pos += 1

            child_pieces = (
                [p_piece]
                if (seg.is_table and len(p_piece) <= config.size * 2)
                else _recursive_split(p_piece, config.size, config.overlap)
            )
            for c_piece in child_pieces:
                c_id = deterministic_chunk_id(
                    tenant_id, collection_id, source_key, seg.page, child_pos, c_piece
                )
                c_hash = hashlib.sha256(c_piece.encode("utf-8")).hexdigest()[:24]
                chunks.append(
                    ChunkRecord(
                        chunk_id=c_id,
                        tenant_id=tenant_id,
                        collection_id=collection_id,
                        generation_id=generation_id,
                        document_id=document_id,
                        parent_id=p_id,
                        position=child_pos,
                        page=seg.page,
                        section_path=seg.section_path,
                        text=c_piece,
                        display_name=display_name,
                        public_url=public_url,
                        source_hash=c_hash,
                        language=language,
                        is_parent=False,
                        metadata=meta,
                        acl=acl,
                    )
                )
                child_pos += 1

    return chunks
