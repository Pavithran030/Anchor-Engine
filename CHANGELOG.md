# Changelog

The project now lives at [Pavithran030/anchor-rag](https://github.com/Pavithran030/anchor-rag). Use the current repository name to browse the source for [0.1.0](https://github.com/Pavithran030/anchor-rag/tree/v0.1.0) and [0.1.1](https://github.com/Pavithran030/anchor-rag/tree/v0.1.1). The GitHub repository was previously named `Anchor-Engine`. PyPI attestations record the repository and workflow identity used when each file was published.

## 0.1.1 (2026-12-09)

Fixes from a full parallel code review of 0.1.0.

### Package audit fixes

- Enforced tenant and operator provider policies across ingestion, retrieval, and generation. AutoTune exports only tuning settings.
- Added conditional document writes, preserved ACL changes across rollback, and protected active data during rebuilds and purges.
- Applied privacy gates to headings and display names, and removed erased records from registered push sources and structured audit metadata.
- Isolated cache entries, made Redis quotas and expiry apply per entry, and added durable Qdrant recovery for interrupted writes and deletes.
- Scoped source IDs, made incomplete syncs preserve existing records, and added recoverable job leases with durable attempt history.
- Aligned JSON and streaming fallback and verification behavior, bounded provider attempts, and made evaluation gates report missing data.
- Kept console data scoped to the current credentials and restricted global metrics to operators.
- Tightened configuration validation and raised the MCP dependency floor to 2.3.0. Older registered source records without source provenance should be migrated through a fresh collection. See the README for the upgrade steps.

- **API:** inline `POST /v1/documents` calls without `document_id`/`source_uri` no longer share one document id (they silently overwrote each other); whitespace-only content is rejected; nested `metadata_filter` values return 422 instead of 500.
- **Generation:** empty LLM answers (safety blocks, exhausted token budget) are treated as provider failures, never as verified answers, and are never cached. OpenAI/Azure streams with empty `choices` chunks no longer abort; Ollama mid-stream errors are surfaced; Anthropic temperature is clamped to its 0–1 range.
- **CRAG loop:** `grading: always` now always grades; `max_rewrites` is honoured for every lane; agentic decomposition splits multi-part questions.
- **Retrieval:** Unicode (accented, Cyrillic, CJK) queries work for BM25, the hash embedder and the lexical reranker; NaN rerank scores rank last; the context builder truncates oversized blocks to the token budget.
- **Ingestion:** empty, comment-only and XHTML pages parse cleanly; nested HTML blocks are no longer indexed twice; crawled PDFs/Office files keep their binary bytes.
- **Stores:** SQLite work is cancellation-safe (a cancelled request can no longer leak a half-finished transaction to the next one); `close()` waits for in-flight reads; memory-store sibling and dense-search behaviour now match the other adapters; pgvector queries with a mismatched dimension return no hits instead of an error.
- **Jobs:** claiming is atomic across processes, and only stale `running` jobs are reclaimed on start-up.
- **Eval:** retrieval metrics rank documents rather than duplicate chunks (nDCG can no longer exceed 1).
- **Streaming parity:** `/answer/stream` now applies `on_unsupported: regenerate` like `/answer`; after a regeneration both report the provider that produced the returned answer.
- **Gemini embeddings** are sent in batches of 100 (the API limit) and the returned vector count is validated.
- **PDFs** protected only by an owner password are opened; truly password-protected PDFs fail with a clear error.
- **Router:** "multiple" alone no longer forces the slower complex lane.


## 0.1.0 (2026-12-08)

First public release, published on PyPI as **`anchor-rag`** (the name `anchor-engine` belongs to an unrelated project). The import package and CLI are still `anchor`.

### Security hardening
- Authentication fails closed. Anonymous header-trusted mode is a loopback-only development convenience, disabled whenever API keys or a JWT secret exist, and never grants admin. JWTs need `exp`/`sub` and a secret of at least 32 bytes.
- Object-level authorization: documents are owned by their ingester. Overwrite, re-permission, and delete require ownership or tenant admin. Collection settings, rollbacks, sources, job retries, metrics, and AutoTune are admin-only. `/metrics` requires the admin key.
- Source connectors are admin-only and governed by `security.sources` (allowed types, filesystem roots, SQL DSN allow-list, web domains). The push connector can no longer write into other tenants.
- MCP tools no longer accept tenant/user/roles arguments. stdio binds an identity at launch; streamable-http verifies bearer tokens.
- Eval runs are tenant-scoped, and eval items can no longer impersonate users or roles.
- SSRF: DNS-pinned fetches (rebinding-safe), IPv4-mapped/CGNAT/non-global blocking, response size caps.
- Ingestion: size limit enforced before parsing, zip-bomb screening for Office files, ACL-aware idempotency (tightening permissions on re-ingest now takes effect), no stale chunks when a document shrinks.
- Generation: strict verification buffers streamed answers (no unverified text leaks), unverified answers are never cached, and markdown-image / secret-URL exfiltration is stripped from buffered and streamed output.
- Semantic cache scope must include tenant and ACL. Per-tenant cache capacity limits.
- Per-credential rate limiting and pure-ASGI security headers (CSP, COOP/CORP, HSTS on HTTPS).

### Privacy
- Erasure and ACL updates apply to every index generation, so rollbacks cannot resurrect erased or re-permissioned data.
- `erase_owner_data` pseudonymizes the data subject in the audit log. New `anchor erase`, `anchor purge-generations`, and `POST /v1/admin/erase`.
- Optional `<PROVIDER>_DATA_POLICY` tags for free API tiers.

### Backends
- `PostgresPgvectorStore` completed: documents, generations, settings, rollback, purge, metadata filters, connection pooling, and pgvector HNSW with a `real[]` fallback.
- `QdrantStore` rebuilt on SQLite (records + BM25) with Qdrant as the dense index; all Store operations supported.
- `store.backend` / `cache.backend` are honoured (no silent fallback to SQLite). Redis cache is bounded and uses SCAN.
- Persistent source registry, targeted job claiming, and recovery of stalled jobs.

### Performance
- Embedded store: SQLite I/O off the event loop, WAL reader pool, rowid-linked FTS maintenance, cached normalized vector matrix per generation, O(1) generation fingerprinting. On 3,000 documents ingest went from 110 s to 2.3 s and dense search from 144 ms to 18 ms.
- Connectors, cache, and audit I/O moved off the event loop. Removed the unused `scipy` dependency.

### Other
- Real Anthropic streaming. Per-provider default models (an unset model no longer falls back to `gpt-4o-mini`).
- Follow-up questions are condensed with the previous turn for retrieval.
- The `anchor.api.app` import no longer builds an engine as a side effect.
- Strict mypy, extended ruff rules (security + async), CI workflow, and regression tests for every fix.


## 0.1.0-pre (2026-12-08, internal)

- Initial release of `anchor-rag` on branch `rag-pack` as an installable Apache-2.0 Python package (`pip install anchor-rag`).
- **Storage & Security:** SQLite WAL + FTS5 hybrid store (`EmbeddedStore`, zero `pickle`), immutable index generations & atomic rollback, mandatory tenant partitioning, ACL-in-query filtering, scoped semantic cache, PII detection/redaction, prompt-injection scanning, SSRF protection, constant-time admin key & JWT auth, SQLite audit log.
- **Ingestion & Parsing:** Replaced core AGPL `pymupdf` dependency with permissive `pypdf` (`BSD-3-Clause`) for the default 3-tier PDF cascade (keeping `[pdf-agpl]` opt-in), plus DOCX, PPTX, XLSX, HTML, Markdown, CSV, JSON/JSONL, Python AST, and `LocalFilesystemConnector`, `GitRepoConnector`, `SQLTableConnector`, ethical `robots.txt`-aware `WebCrawlerConnector`, and `PushApiConnector`.
- **CRAG Control & Generation:** Adaptive routing (`no_retrieval`, `simple`, `complex`, opt-in `agentic`), RRF fusion (`k=60`), calibrated reranking, confidence-gated batched grading, bounded rewrites, auto `.env` provider discovery (`GeminiProvider`, `GroqProvider`, `OpenAICompatibleProvider`, `AnthropicProvider`, `OllamaProvider`), data-policy tags, claim verification, and verbatim extractive fallback.
- **Package Ergonomics & Compliance:** Public top-level exports in `anchor`, PEP 561 `py.typed`, async context manager (`async with AnchorEngine()`), `ingest_text()`, `erase_owner_data()`, bundled Admin Console assets inside wheels, `evaluate_compliance()` & `anchor compliance` preflight check, plus `NOTICE`, `THIRD_PARTY_LICENSES.md`, `PRIVACY.md`, `ETHICS.md`, and `MODEL_CARD.md`.
