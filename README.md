# Anchor

**A standalone, drop-in, production-grade RAG engine.**  
*(Local-first, zero-Docker implementation ready for local testing prior to containerization and deployment.)*

---

## Architecture Highlights

Anchor follows a Hexagonal (Ports & Adapters) architecture separating pure domain contracts from storage, retrieval, control-loop, generation, and delivery surfaces:

- **Storage Plane (`anchor/store/`):**
  - `EmbeddedStore` (default zero-infra local tier): SQLite WAL + **FTS5 persistent BM25** + packed IEEE-754 float32 NumPy dense index (**zero `pickle` deserialization**).
  - Immutable **index generations** (`index_generations`) with atomic `active_generation_id` swap and one-command `rollback`.
  - Per-collection **version fingerprints** (`chunk_count` + SHA-256 of active chunk IDs & ACLs) for scoped cache invalidation.
  - Optional scalable adapters (`PostgresPgvectorStore`, `QdrantStore`) conforming to the same `Store` protocol.
- **Security & Isolation (`anchor/security/`):**
  - Mandatory `tenant_id` partitioning across documents, chunks, caches, and audit logs.
  - **ACL-in-query** filtering pushed directly into SQLite FTS5 / dense / Postgres / Qdrant queries (never post-filter only).
  - Scoped **Semantic Cache** (`anchor/cache/`) keyed by `(tenant_id, acl_scope_hash, collection_id, collection_version, index_generation)` with strict non-cacheability guards for multi-turn, error, truncated, extractive-fallback, and low-confidence `fail_open` answers.
  - Constant-time admin key comparison (`hmac.compare_digest`), HS256 JWT + API key auth, PII detection/redaction, prompt-injection scanning/sanitization, SSRF protection, security headers, and immutable SQLite audit logs.
- **Ingestion Plane (`anchor/ingest/`):**
  - **3-tier PDF cascade** (`native` PyMuPDF -> `low_level` block extraction -> local `ocr` hook), plus DOCX, PPTX, XLSX, Markdown (header-aware + intact tables), HTML, CSV, JSON/JSONL, and Python AST parsing.
  - Parent-child & header-aware chunkers with **deterministic SHA-256 chunk IDs** (idempotent re-ingestion skips unchanged embeddings).
  - Connectors: `LocalFilesystemConnector`, `GitRepoConnector`, `SQLTableConnector` (`anchor attach`), `WebCrawlerConnector`, `PushApiConnector`.
  - Persistent SQLite job queue with idempotency keys, retries, and dead-letter state.
- **Retrieval & CRAG Control (`anchor/retrieve/`, `anchor/control/`):**
  - **Adaptive Query Router**: `no_retrieval`, `simple`, `complex`, and opt-in `agentic` lanes with exact-identifier detection.
  - Parallel sparse + dense retrieval fused via **Reciprocal Rank Fusion (`k=60`)** and calibrated cross-encoder reranking.
  - Explicit **CRAG State Machine** with confidence gate (`τ`), single batched JSON grading (`fail_open` / `fail_closed`), bounded query rewriting (`max_rewrites`), and honest `insufficient_context` degradation.
- **Generation & Resilience (`anchor/generate/`):**
  - Untrusted-context prompt isolation, source shielding (`Document 1..N`), streaming & buffered `<think>...</think>` sanitization, circuit breakers, **data-policy tags** (`local`, `trusted-cloud`, `public-free-tier`), **extractive grounded fallback** (never-500 on answer endpoints), and claim-level citation verification.
- **Integration Surfaces:**
  - In-process Python SDK (`AnchorEngine`) & HTTP SDK (`AnchorClient`, `AsyncAnchorClient`).
  - FastAPI REST + OpenAPI + SSE (`/v1/answer/stream`) + OpenAI-compatible (`/v1/chat/completions`).
  - FastMCP (`MCPServer`) over `stdio` and `streamable-http` (`anchor/mcp/server.py`).
  - Typer CLI (`anchor`) & zero-dependency JS/TS SDK (`sdk/js/`).
  - Minimal **Telemetry Workbench Admin Console** (`console/`) served at `/`.
- **Evaluation & AutoTune (`anchor/eval/`, `benchmarks/`):**
  - Lane-aware IR + grounding/faithfulness + router + citation metrics, synthetic eval generation with upfront cost estimate, CI `--fail-under` gate, and **AutoTune v1** Pareto optimizer with `τ` calibration.

---

## Local Verification & Measured Benchmark Summary

Run the full local verification suite (no Docker required):

```bash
uv sync --python 3.11
uv run ruff check anchor/ tests/ benchmarks/ examples/
uv run pytest
node --test sdk/js/test.mjs
uv run python benchmarks/run_benchmark.py
```

### Measured Benchmark Output (`benchmarks/run_benchmark.py`)

Measured locally on the bundled multi-domain benchmark corpus (`7` queries spanning single-hop, exact-identifier `ERR-401`/`ERR-503`, comparative `complex`, `no_retrieval`, and `unanswerable` probes):

| System | nDCG@10 | MRR | Router Acc | Abstention Acc | Mean LLM Calls | Cache Hit Latency |
|---|---|---|---|---|---|---|
| Naive Dense-Only Baseline | 0.9262 | 0.9000 | — | — | 2.5714 | — |
| **Anchor (Hybrid + RRF + Rerank + Adaptive CRAG)** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.8571** (-27.78%) | **0.176 ms** |

---

## Documentation & Examples

- [Quickstart Guide](docs/quickstart.md)
- [Architecture Specification](docs/superpowers/specs/2026-12-08-anchor-design.md)
- [ADRs (`001`–`004`)](docs/adr/ADR-001-runtime.md)
- [Example Pipeline YAML](examples/pipeline.yaml)
- [FastAPI Attach Example](examples/fastapi_attach_app.py)
- [Node.js SDK Example](examples/node_attach.mjs)
- [Security Policy](SECURITY.md)

## License

Apache-2.0 — see [LICENSE](LICENSE).
