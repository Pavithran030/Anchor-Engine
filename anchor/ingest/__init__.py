"""Anchor ingestion plane."""

from anchor.ingest.chunkers import chunk_parsed_document, deterministic_chunk_id
from anchor.ingest.connectors import (
    GitRepoConnector,
    LocalFilesystemConnector,
    PushApiConnector,
    SQLTableConnector,
    WebCrawlerConnector,
    get_connector,
)
from anchor.ingest.contextualizer import ChunkContextualizer
from anchor.ingest.gates import QualityGateReport, apply_quality_gates, detect_language_simple
from anchor.ingest.parsers import ParsedDocument, ParsedSegment, parse_document_content
from anchor.ingest.pipeline import IngestionPipeline, IngestResult
from anchor.ingest.queue import SQLitePersistentJobQueue

__all__ = [
    "ChunkContextualizer",
    "GitRepoConnector",
    "IngestResult",
    "IngestionPipeline",
    "LocalFilesystemConnector",
    "ParsedDocument",
    "ParsedSegment",
    "PushApiConnector",
    "QualityGateReport",
    "SQLTableConnector",
    "SQLitePersistentJobQueue",
    "WebCrawlerConnector",
    "apply_quality_gates",
    "chunk_parsed_document",
    "detect_language_simple",
    "deterministic_chunk_id",
    "get_connector",
    "parse_document_content",
]
