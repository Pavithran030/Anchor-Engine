"""End-to-end idempotent ingestion pipeline: parse -> gates -> chunk -> contextualize -> embed -> store."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from asyncer import asyncify

from anchor.core.config import PipelineConfig
from anchor.core.interfaces import Embedder, Store
from anchor.core.models import DocumentInput, DocumentRecord
from anchor.ingest.chunkers import chunk_parsed_document
from anchor.ingest.contextualizer import ChunkContextualizer
from anchor.ingest.gates import apply_quality_gates
from anchor.ingest.parsers import OCRCallable, parse_document_content


@dataclass
class IngestResult:
    """Summary returned after ingesting a document."""

    document_id: str
    collection_id: str
    generation_id: str
    chunks_written: int
    chunks_skipped: int
    embeddings_computed: int
    chunk_ids: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    parser_tier_used: str = "text"


class IngestionPipeline:
    """Orchestrates document parsing, quality gates, chunking, embedding, and atomic persistence."""

    def __init__(
        self,
        *,
        store: Store,
        embedder: Embedder,
        config: PipelineConfig,
        contextualizer: ChunkContextualizer | None = None,
        ocr_fn: OCRCallable | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.config = config
        self.contextualizer = contextualizer or ChunkContextualizer(
            max_chunks_per_doc=config.ingestion.contextualize.max_chunks_per_doc
        )
        self.ocr_fn = ocr_fn

    async def ingest_document(
        self,
        doc_input: DocumentInput,
        *,
        generation_id: str | None = None,
    ) -> IngestResult:
        col = await self.store.ensure_collection(doc_input.tenant_id, doc_input.collection_id)
        target_gen_id = generation_id or col.active_generation_id

        raw_bytes = (
            doc_input.content.encode("utf-8")
            if isinstance(doc_input.content, str)
            else doc_input.content
        )
        content_hash = hashlib.sha256(raw_bytes).hexdigest()[:32]
        document_id = doc_input.document_id or (
            "doc_" + hashlib.sha256(
                f"{doc_input.tenant_id}|{doc_input.collection_id}|{doc_input.source_uri}".encode()
            ).hexdigest()[:16]
        )

        # Parse off the event loop (PDF/Office parsing can be CPU-bound)
        parsed = await asyncify(parse_document_content)(
            doc_input.content,
            filename=doc_input.display_name or doc_input.source_uri,
            mime_type=doc_input.mime_type,
            pdf_cascade=list(self.config.ingestion.pdf.cascade),
            ocr_dpi=self.config.ingestion.pdf.ocr_dpi,
            ocr_fn=self.ocr_fn,
            pdf_engine=self.config.ingestion.pdf.engine,
        )

        parsed, gate_report = apply_quality_gates(
            parsed, self.config.ingestion, raw_size_bytes=len(raw_bytes)
        )

        chunks = chunk_parsed_document(
            parsed_doc=parsed,
            document_id=document_id,
            tenant_id=doc_input.tenant_id,
            collection_id=doc_input.collection_id,
            generation_id=target_gen_id,
            source_uri=doc_input.source_uri,
            display_name=doc_input.display_name,
            public_url=doc_input.public_url,
            acl=doc_input.acl,
            base_metadata=doc_input.metadata,
            config=self.config.ingestion.chunker,
            language=gate_report.language,
        )

        if self.config.ingestion.contextualize.enabled and chunks:
            doc_gist = parsed.segments[0].text[:240] if parsed.segments else ""
            await self.contextualizer.contextualize(
                chunks, document_title=doc_input.display_name, doc_gist=doc_gist
            )

        # Idempotency check: skip re-embedding when all chunk IDs & source hashes match active store
        existing_hashes = await self.store.get_existing_chunk_hashes(
            doc_input.tenant_id, doc_input.collection_id, target_gen_id
        )
        all_unchanged = bool(chunks) and all(
            existing_hashes.get(c.chunk_id) == c.source_hash for c in chunks
        )
        if all_unchanged:
            return IngestResult(
                document_id=document_id,
                collection_id=doc_input.collection_id,
                generation_id=target_gen_id,
                chunks_written=0,
                chunks_skipped=len(chunks),
                embeddings_computed=0,
                chunk_ids=[c.chunk_id for c in chunks],
                warnings=gate_report.warnings,
                parser_tier_used=parsed.parser_tier_used,
            )

        searchable_chunks = [c for c in chunks if not c.is_parent]
        embeddings_computed = 0
        if searchable_chunks:
            texts = [c.searchable_text for c in searchable_chunks]
            vectors = await self.embedder.embed_documents(texts)
            for chunk, vec in zip(searchable_chunks, vectors, strict=True):
                chunk.embedding = vec
            embeddings_computed = len(vectors)

        doc_record = DocumentRecord(
            document_id=document_id,
            tenant_id=doc_input.tenant_id,
            collection_id=doc_input.collection_id,
            generation_id=target_gen_id,
            source_uri=doc_input.source_uri,
            display_name=doc_input.display_name,
            public_url=doc_input.public_url,
            content_hash=content_hash,
            mime_type=parsed.mime_type,
            language=gate_report.language,
            chunk_count=len(chunks),
            metadata=doc_input.metadata,
            acl=doc_input.acl,
        )
        await self.store.upsert_document_and_chunks(
            doc_record, chunks, generation_id=target_gen_id
        )

        return IngestResult(
            document_id=document_id,
            collection_id=doc_input.collection_id,
            generation_id=target_gen_id,
            chunks_written=len(chunks),
            chunks_skipped=0,
            embeddings_computed=embeddings_computed,
            chunk_ids=[c.chunk_id for c in chunks],
            warnings=gate_report.warnings,
            parser_tier_used=parsed.parser_tier_used,
        )

    async def reindex_collection(
        self,
        tenant_id: str,
        collection_id: str,
        documents: list[DocumentInput],
    ) -> str:
        """Zero-downtime reindex into a fresh immutable generation and swap atomically."""
        gen = await self.store.create_generation(tenant_id, collection_id)
        for doc in documents:
            await self.ingest_document(doc, generation_id=gen.generation_id)
        await self.store.activate_generation(tenant_id, collection_id, gen.generation_id)
        return gen.generation_id


def make_idempotency_key(tenant_id: str, collection_id: str, source_uri: str, content_hash: str) -> str:
    """Create stable job idempotency key."""
    return hashlib.sha256(
        f"{tenant_id}|{collection_id}|{source_uri}|{content_hash}".encode()
    ).hexdigest()[:24]
