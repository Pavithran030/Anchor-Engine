"""End-to-end idempotent ingestion pipeline: parse -> gates -> chunk -> contextualize -> embed -> store."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass, field

from asyncer import asyncify

from anchor.core.config import PipelineConfig
from anchor.core.errors import DocumentConflictError, IngestionError
from anchor.core.interfaces import Embedder, Store
from anchor.core.models import DocumentInput, DocumentRecord, DocumentRevision
from anchor.ingest.chunkers import chunk_parsed_document
from anchor.ingest.contextualizer import ChunkContextualizer
from anchor.ingest.gates import apply_quality_gates
from anchor.ingest.parsers import OCRCallable, ParsedDocument, parse_document_content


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


def _document_fingerprint(doc: DocumentInput) -> str:
    """Hash of everything besides content that must force a rewrite when it changes."""
    payload = json.dumps(
        {
            "acl": doc.acl.model_dump(mode="json"),
            "metadata": doc.metadata,
            "display_name": doc.display_name,
            "public_url": doc.public_url,
            "source_uri": doc.source_uri,
        },
        sort_keys=True,
        default=str,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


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

    @staticmethod
    def derive_document_id(doc_input: DocumentInput) -> str:
        """Stable document id derived from tenant, collection, and source URI."""
        return "doc_" + hashlib.sha256(
            f"{doc_input.tenant_id}|{doc_input.collection_id}|{doc_input.source_uri}".encode()
        ).hexdigest()[:16]

    async def ingest_document(
        self,
        doc_input: DocumentInput,
        *,
        generation_id: str | None = None,
        expected_owner: str | None = None,
        expected_revision: DocumentRevision | None = None,
        parsed_document: ParsedDocument | None = None,
    ) -> IngestResult:
        col = await self.store.ensure_collection(doc_input.tenant_id, doc_input.collection_id)
        self.config.check_retrieval_egress(col.allowed_provider_policies, rerank=False)
        target_gen_id = generation_id or col.active_generation_id

        raw_bytes = (
            doc_input.content.encode("utf-8")
            if isinstance(doc_input.content, str)
            else doc_input.content
        )
        if parsed_document is not None:
            raw_bytes = "\n\n".join(segment.text for segment in parsed_document.segments).encode()
        content_hash = hashlib.sha256(raw_bytes).hexdigest()[:32]
        document_id = doc_input.document_id or self.derive_document_id(doc_input)

        # Enforce the size limit *before* any parser touches (or inflates) the payload.
        if len(raw_bytes) > self.config.ingestion.max_file_bytes:
            raise IngestionError(
                f"Document size {len(raw_bytes)} bytes exceeds limit "
                f"{self.config.ingestion.max_file_bytes} bytes"
            )

        # Parse off the event loop (PDF/Office parsing can be CPU-bound)
        if parsed_document is not None:
            parsed = deepcopy(parsed_document)
        else:
            try:
                parsed = await asyncify(parse_document_content)(
                    doc_input.content,
                    filename=doc_input.parser_filename or doc_input.display_name or doc_input.source_uri,
                    mime_type=doc_input.mime_type,
                    pdf_cascade=list(self.config.ingestion.pdf.cascade),
                    ocr_dpi=self.config.ingestion.pdf.ocr_dpi,
                    ocr_fn=self.ocr_fn,
                    pdf_engine=self.config.ingestion.pdf.engine,
                )
            except IngestionError:
                raise
            except Exception as exc:
                raise IngestionError(f"Failed to parse document: {type(exc).__name__}") from exc

        parsed, gate_report = apply_quality_gates(
            parsed, self.config.ingestion, raw_size_bytes=len(raw_bytes),
            display_name=doc_input.display_name,
        )
        doc_input = doc_input.model_copy(update={"display_name": gate_report.display_name})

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

        if not chunks:
            raise IngestionError("No indexable text could be extracted")

        if self.config.ingestion.contextualize.enabled and chunks:
            doc_gist = parsed.segments[0].text[:240] if parsed.segments else ""
            await self.contextualizer.contextualize(
                chunks, document_title=doc_input.display_name, doc_gist=doc_gist,
                allowed_policies=set(self.config.security.allowed_provider_policies).intersection(col.allowed_provider_policies),
            )

        # Idempotency: the per-chunk hash also covers the document ACL, metadata, and naming so a
        # re-ingest that only tightens permissions is never skipped. The document's existing chunk
        # set must match exactly, so a shrinking document never leaves stale chunks behind.
        doc_fingerprint = _document_fingerprint(doc_input)
        for chunk in chunks:
            chunk.source_hash = hashlib.sha256(
                json.dumps([chunk.source_hash, doc_fingerprint, chunk.section_path, chunk.page,
                            chunk.searchable_text, self.embedder.model_name, self.embedder.dimension],
                           ensure_ascii=False).encode()
            ).hexdigest()[:32]
        existing_chunks = await self.store.get_document_chunks(
            doc_input.tenant_id,
            doc_input.collection_id,
            document_id,
            generation_id=target_gen_id,
        )
        existing_map = {c.chunk_id: c.source_hash for c in existing_chunks}
        new_map = {c.chunk_id: c.source_hash for c in chunks}
        all_unchanged = bool(chunks) and existing_map == new_map and all(c.acl == doc_input.acl for c in existing_chunks)
        if all_unchanged:
            if expected_revision is not None:
                current = await self.store.get_document(doc_input.tenant_id, doc_input.collection_id, document_id)
                if expected_revision == "absent" or current is None or current.revision != expected_revision:
                    raise DocumentConflictError("Document changed during the request")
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
                if len(vec) != self.embedder.dimension:
                    raise IngestionError("Embedder returned an unexpected dimension")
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
            doc_record, chunks, generation_id=target_gen_id, expected_owner=expected_owner,
            expected_revision=expected_revision,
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
        if any(d.tenant_id != tenant_id or d.collection_id != collection_id for d in documents):
            raise IngestionError("Reindex documents must belong to the target collection and tenant")
        collection = await self.store.ensure_collection(tenant_id, collection_id)
        snapshot = collection.model_copy(deep=True)
        gen = await self.store.create_generation(tenant_id, collection_id)
        try:
            for doc in documents:
                await self.ingest_document(doc, generation_id=gen.generation_id)
            await self.store.activate_generation(
                tenant_id, collection_id, gen.generation_id, expected_collection=snapshot,
            )
        except BaseException:
            await self.store.fail_generation(tenant_id, collection_id, gen.generation_id)
            raise
        return gen.generation_id


def make_idempotency_key(tenant_id: str, collection_id: str, source_uri: str, content_hash: str) -> str:
    """Create stable job idempotency key."""
    return hashlib.sha256(
        f"{tenant_id}|{collection_id}|{source_uri}|{content_hash}".encode()
    ).hexdigest()[:24]
