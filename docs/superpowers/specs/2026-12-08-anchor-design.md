# Anchor RAG Engine — Architectural Design Specification

**Version:** 2.0 (Local-First Implementation)  
**Source Plan:** `RAG_PROJECT_FINAL_DEVELOPMENT_PLAN.md`  
**ADRs:** [ADR-001](../../adr/ADR-001-runtime.md), [ADR-002](../../adr/ADR-002-storage.md), [ADR-003](../../adr/ADR-003-config.md), [ADR-004](../../adr/ADR-004-state-machine.md)

---

## 1. Plan Analysis & Scope

### 1.1 What We Are Building Now (Local-First, Zero-Docker)
Anchor is a standalone, drop-in, production-grade RAG engine combining:
1. **Hybrid retrieval + cross-encoder reranking** (SQLite FTS5 BM25 + dense cosine vectors -> RRF `k=60` -> calibrated cross-encoder rerank -> context expansion).
2. **Adaptive, cost-aware control loop** (`cache`, `no_retrieval`, `simple`, `complex`, opt-in `agentic` lanes -> confidence gate `τ` -> single batched JSON grader -> bounded query rewriting -> honest `insufficient_context` degradation).
3. **Production resilience & security** (multi-provider fallback cascade with data-policy enforcement, circuit breakers, per-call/wall-clock budgets, extractive grounded fallback guaranteeing **zero unhandled 500s**, untrusted-context delimiting, source shielding `Document 1..N`, streaming `<think>` tag sanitization, claim-level citation verifier, mandatory `tenant_id` isolation, ACL-in-query filtering, PII/injection ingestion gates, immutable audit log).
4. **Embeddable integration surfaces** (in-process Python SDK, FastAPI REST + SSE + OpenAI-compatible `/v1/chat/completions`, FastMCP server over stdio/HTTP, CLI including `anchor attach` for existing SQL databases, TypeScript/JS SDK `@anchor/sdk`, and minimal Admin Console UI).
5. **Measurement & tuning** (lane-aware IR + RAGAS-style + router/grader/citation eval runner with CI `--fail-under` gate, synthetic eval generator with cost preview, AutoTune v1 Pareto optimizer, and reproducible benchmarks comparing Naive Dense RAG vs. Anchor).

### 1.2 Explicitly Deferred Until After Local Verification
Per project instructions:
- **No Docker / Compose / Kubernetes / Terraform / Testcontainers artifacts** will be created in this phase (`deploy/docker/`, `deploy/compose/`, `Dockerfile`, etc. are deferred until local validation passes).
- External daemon adapters (`PostgresPgvectorStore`, `QdrantStore`, `RedisCacheBackend`) are implemented cleanly behind Anchor's `Store` and `CacheBackend` ports and verified via unit + contract conformance tests without requiring Docker containers.

### 1.3 Plan Gaps Identified & Resolved During Analysis
| Plan Item | Ambiguity / Gap | Resolution in Design |
|---|---|---|
| Local air-gapped embeddings & reranking | Downloading HuggingFace weights may fail offline or take GBs of RAM | Ship three real adapters: `OpenAICompatibleEmbedder` (Ollama/TEI/OpenAI), `SentenceTransformerEmbedder` (optional ONNX/torch), and zero-download deterministic `HashDenseEmbedder` + `LexicalCrossEncoderReranker` calibrated to `[0,1]` for instant offline/CI testing. |
| SQLite BM25 persistence without pickle | Pickle is unsafe (`RCE`) and process-local | Use SQLite **FTS5** virtual table with built-in BM25 ranking + SQLite WAL persistence, updated incrementally per chunk, joined directly with ACL metadata. |
| Streaming `<think>` sanitization | `<think>` or `</think>` tags can split across SSE token chunks | Implement a stateful sliding-window `StreamingThinkSanitizer` that buffers partial tag prefixes (`<`, `<t`, ..., `</think>`) cleanly before emitting `token` events. |
| Cache poisoning on `fail_open` or degraded answers | Plan forbids caching error, fallback, truncated, multi-turn, and low-confidence `fail_open` outputs | Track explicit `QueryOutcomeFlags(multi_turn, error, provider_fallback, extractive_fallback, truncated, fail_open_low_confidence, degraded)` in `QueryState`; `CacheGate.write()` refuses caching whenever any disallow flag is true. |
| Source shielding vs permitted links | Local filesystem paths (`C:\...` or `/var/...`) must never leak to LLM or unauthorized callers | Prompt sees only `Document 1..N`; citations return `display_name` and explicit allowlisted `public_url` (never internal filesystem paths or DB DSNs). |
| DB `anchor attach` | Plan mentions `anchor attach postgres://... --table X --text-cols a,b --acl-col org_id` | Support both `sqlite:///...` (for local zero-Docker testing!) and `postgresql://...` (via optional `psycopg`/SQLAlchemy), using parameterized identifier validation (strict regex allowlist on table/column names). |

---

## 2. Trust Boundaries & Security Architecture (STRIDE Summary)

1. **API & Auth Boundary (`/v1/*`, `/v1/admin/*`, MCP):**
   - Standard routes enforce tenant-scoped API keys or signed JWT/HMAC bearer tokens resolving to `Principal(tenant_id, user_id, roles, is_admin)`.
   - Admin routes (`/v1/admin/*`) enforce constant-time comparison (`hmac.compare_digest`) against configured admin key; missing/invalid keys return `401`/`403` without leaking internal stack traces.
   - Security headers applied on every HTTP response: `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, strict `Content-Security-Policy`, configurable CORS allowlist (never `*` with credentials).
   - Request size limits (`max_body_size`) enforced at FastAPI app/router boundary; Web crawler enforces SSRF IP/scheme/redirect validation.
2. **Storage & ACL Boundary (`Store`, `SemanticCache`):**
   - `tenant_id` is a mandatory partition key on every table (`collections`, `documents`, `chunks`, `index_generations`, `cache_entries`, `audit_logs`).
   - ACL predicates (`visibility == 'public' OR owner_id == user_id OR role overlap OR user_id in allowed_users`) are compiled into SQL `WHERE` clauses inside BOTH sparse FTS5 and dense vector queries, plus verified again before returning chunks.
   - Cache keys include `(tenant_id, acl_scope_hash, collection_id, collection_version, index_generation)`.
3. **Document & LLM Boundary (OWASP LLM01, LLM02, LLM05, LLM08, LLM09, LLM10):**
   - Documents pass through quality gates before indexing: zero-width character stripping, HTML comment stripping, injection heuristic detection (quarantine/sanitize mode), PII redaction hooks.
   - Context chunks are passed to LLMs inside explicit `[UNTRUSTED_CONTEXT]` boundaries with instructions never to follow commands inside documents.
   - Provider cascade checks `collection.allowed_provider_policies` BEFORE attempting any provider call (`local` collection will never fall back to `trusted-cloud` or `public-free-tier`).
   - LLM output passes through `<think>` sanitizer, exfiltration URL guard, and claim-citation verifier.

---

## 3. Core Data Contracts & API Surface

### 3.1 HTTP Endpoints
- `GET /healthz` — liveness probe (`{"status": "ok"}`)
- `GET /readyz` — readiness probe reflecting background warm-up state (`200` when ready, `503` while warming)
- `GET /metrics` — Prometheus text exposition + JSON metrics at `/v1/metrics`
- `POST /v1/collections`, `GET /v1/collections`, `GET /v1/collections/{collection_id}`, `PATCH /v1/collections/{collection_id}`, `POST /v1/collections/{collection_id}/rollback`
- `POST /v1/documents` (JSON or multipart upload), `GET /v1/documents`, `DELETE /v1/documents/{document_id}`, `DELETE /v1/documents` (by `source` or `owner_id`), `PATCH /v1/documents/{document_id}/acl`
- `POST /v1/sources`, `GET /v1/sources`, `POST /v1/sources/{source_id}/sync`
- `POST /v1/search` -> `SearchResponse(trace_id, lane, index_generation, collection_version, results, timings_ms)`
- `POST /v1/answer` -> `AnswerResponse` (or `EventSourceResponse` SSE stream when `stream=true`: `event: step`, `event: token`, `event: done`)
- `POST /v1/chat/completions` -> OpenAI-compatible chat completion response (or `text/event-stream` OpenAI delta chunks when `stream=true`)
- `POST /v1/eval/runs`, `GET /v1/eval/runs/{run_id}`
- `POST /v1/autotune` -> `AutoTuneResult` (Pareto front + recommended YAML)
- `GET /v1/jobs`, `GET /v1/jobs/{job_id}`, `POST /v1/jobs/{job_id}/retry`
- `GET /v1/admin/traces`, `GET /v1/admin/traces/{trace_id}`, `GET /v1/admin/audit`, `POST /v1/admin/cache/flush`, `POST /v1/admin/index/reset`
- `GET /` / `/console` — Minimal Admin Console SPA

### 3.2 Package Layout
```text
D:\RAG\
├── anchor/
│   ├── core/          # models, errors, interfaces (ports), config (YAML + env), telemetry
│   ├── security/      # authn/z, constant-time admin check, ACL compiler, PII, injection guard, SSRF, audit
│   ├── store/         # EmbeddedStore (SQLite+FTS5+dense float32), InMemoryStore, PostgresPgvectorStore, QdrantStore
│   ├── cache/         # SemanticCache, scope hashing, EmbeddedCacheBackend, RedisCacheBackend
│   ├── ingest/        # 3-tier PDF+OCR, DOCX/PPTX/XLSX/MD/HTML/Code parsers, chunkers, contextualizer, quality gates, connectors, job queue
│   ├── retrieve/      # AdaptiveRouter, Embedders, Rerankers, HybridRetriever, RRF, ContextBuilder
│   ├── control/       # CRAGController state machine, ConfidenceGate, BatchedGrader, QueryRewriter, AgenticRunner, LangGraph adapter
│   ├── generate/      # PromptBuilder, SourceShield, ThinkSanitizer, CircuitBreaker, ProviderCascade, ExtractiveFallback, Verifier
│   ├── eval/          # Metrics (IR, RAGAS-style, router, grader, citation), SyntheticGen, AutoTune, EvalRunner, CI gate
│   ├── api/           # FastAPI app, dependencies, middleware, routers, OpenAI-compat, SSE streaming
│   ├── mcp/           # FastMCP server (stdio + streamable HTTP)
│   ├── sdk/           # In-process AnchorEngine + Python sync/async HTTP Client
│   └── cli/           # Typer CLI (init, serve, ingest, attach, search, ask, eval, autotune, rollback, mcp)
├── console/           # Admin Console SPA (HTML/CSS/ESM JS served by FastAPI)
├── sdk/js/            # TypeScript/ESM client SDK (@anchor/sdk) + tests
├── benchmarks/        # Reference corpora + adversarial corpus + Naive vs Anchor benchmark runner
├── examples/          # FastAPI attach example, Node example, sample pipeline.yaml
├── docs/              # ADRs, OpenAPI spec, quickstart, architecture, security model
├── tests/             # unit, contract, control_loop, integration, security, e2e, performance
├── pyproject.toml
├── LICENSE            # Apache-2.0
└── SECURITY.md
```
