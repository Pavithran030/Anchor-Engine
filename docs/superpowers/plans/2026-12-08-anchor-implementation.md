# Anchor RAG Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build Anchor as a self-contained, drop-in, production-grade local RAG engine matching `RAG_PROJECT_FINAL_DEVELOPMENT_PLAN.md` without Docker, verified end-to-end locally.

**Architecture:** Hexagonal/Clean Architecture with pure domain models and async ports in `anchor/core/`, SQLite+FTS5+float32 `EmbeddedStore` in `anchor/store/`, explicit CRAG state machine in `anchor/control/`, provider cascade + extractive fallback in `anchor/generate/`, and FastAPI/SSE/OpenAI-compat/FastMCP/Typer/Admin Console delivery surfaces.

**Tech Stack:** Python 3.11+, uv, FastAPI 0.141+, Pydantic v2, SQLite FTS5, NumPy, SciPy, PyMuPDF, openpyxl, python-pptx, defusedxml, httpx, Typer, PyYAML, mcp (FastMCP), OpenTelemetry SDK, pytest, hypothesis, ruff.

**Spec:** `docs/superpowers/specs/2026-12-08-anchor-design.md`

## Global Constraints
- **NO DOCKER:** Zero Dockerfiles, docker-compose files, or container test runners (`testcontainers`) in this phase.
- **No pickle:** Never use `pickle` or unsafe deserialization for indexes, BM25, vectors, or caches.
- **Never-500 on answer endpoint:** `/v1/answer` and `/v1/chat/completions` must degrade gracefully (`insufficient_context` or `extractive_fallback`) rather than raising unhandled 500s on provider outages.
- **ACL-in-query & Tenant isolation:** `tenant_id` and ACL filters must execute inside sparse and dense retrieval queries (never post-filter only), and cache keys must include `(tenant_id, acl_scope_hash, collection_id, collection_version, index_generation)`.
- **Data-policy enforcement:** Sensitive collections (`allowed_provider_policies: ["local"]`) must never fall back to cloud/public providers.
- **Every API response carries `trace_id`, `lane`, and `index_generation`.**
- **TDD:** Write failing tests before production code for every component.

## Review Focus
1. **Cross-tenant & ACL cache bleed:** Two users in the same tenant with different roles (`["eng"]` vs `["hr"]`) querying identical text must never share cached answers or see restricted chunks.
2. **Split `<think>` tags in SSE streaming:** Tokens arriving as `"<thi"`, `"nk>secret"`, `"</th"`, `"ink>Hello"` must suppress the reasoning block completely and stream `"Hello"`.
3. **Fail-open low-confidence cache poisoning:** When the grader errors under `fail_open`, the answer may serve context, but MUST NOT be written into semantic cache.
4. **3-tier PDF cascade with corrupt/image-only pages:** A PDF with scanned/empty text pages must fall through Tier 1 -> Tier 2 -> Tier 3 OCR without crashing ingestion, keeping page metadata and deterministic chunk IDs intact.
5. **All providers failing or blocked by data policy:** When primary/fallback providers return 429/500/timeout or violate collection data policy, the endpoint returns HTTP 200 with `extractive_fallback=True` and grounded verbatim citations rather than 500.

---

### Task 1: Project Scaffold, Config & Core Domain
- **Files:** `pyproject.toml`, `LICENSE`, `SECURITY.md`, `anchor/__init__.py`, `anchor/core/models.py`, `anchor/core/config.py`, `anchor/core/interfaces.py`, `anchor/core/errors.py`, `anchor/core/telemetry.py`
- **Tests:** `tests/unit/test_config.py`, `tests/unit/test_models.py`
- **Deliverables:** `uv sync` passes; config YAML validation + env substitution + core interfaces and telemetry buffers tested.

### Task 2: Security Primitives & Scoped Audit Log
- **Files:** `anchor/security/auth.py`, `anchor/security/acl.py`, `anchor/security/pii.py`, `anchor/security/injection.py`, `anchor/security/ssrf.py`, `anchor/security/audit.py`, `anchor/security/headers.py`
- **Tests:** `tests/unit/test_security.py`, `tests/security/test_acl_and_injection.py`
- **Deliverables:** Constant-time admin verification, API key/HMAC JWT principal resolution, ACL predicate compiler, PII redaction, zero-width/prompt-injection sanitizer, SSRF URL validator, immutable audit logger.

### Task 3: Storage Plane, Index Generations & Scoped Semantic Cache
- **Files:** `anchor/store/embedded.py`, `anchor/store/memory.py`, `anchor/store/postgres.py`, `anchor/store/qdrant.py`, `anchor/cache/semantic.py`, `anchor/cache/redis_backend.py`
- **Tests:** `tests/contract/test_store_conformance.py`, `tests/unit/test_cache.py`, `tests/unit/test_generations.py`
- **Deliverables:** SQLite WAL + FTS5 persistent BM25 + float32 NumPy dense index, immutable index generations with atomic swap & rollback, per-collection version fingerprint, incremental updates/deletes/ACL rewrites, adapter conformance suite passing, scoped semantic cache enforcing non-cacheability invariants.

### Task 4: Ingestion Plane, 3-Tier PDF + OCR, Chunkers, Connectors & Job Queue
- **Files:** `anchor/ingest/parsers.py`, `anchor/ingest/chunkers.py`, `anchor/ingest/contextualizer.py`, `anchor/ingest/gates.py`, `anchor/ingest/connectors.py`, `anchor/ingest/queue.py`, `anchor/ingest/pipeline.py`
- **Tests:** `tests/unit/test_parsers.py`, `tests/unit/test_chunkers.py`, `tests/unit/test_ingestion_pipeline.py`
- **Deliverables:** 3-tier PDF cascade, DOCX/PPTX/XLSX/HTML/MD/Code(AST) parsers, table-aware + header-aware + parent-child chunkers, deterministic SHA-256 chunk IDs, idempotent skip of unchanged chunks, local FS / Git / SQL table attach / Web crawler / Push connectors, persistent SQLite job queue with retries & dead-letter.

### Task 5: Retrieval Core, Adaptive Router, CRAG Controller & Generation Cascade
- **Files:** `anchor/retrieve/router.py`, `anchor/retrieve/embedders.py`, `anchor/retrieve/rerankers.py`, `anchor/retrieve/hybrid.py`, `anchor/retrieve/context.py`, `anchor/control/state_machine.py`, `anchor/control/grader.py`, `anchor/control/rewriter.py`, `anchor/control/agentic.py`, `anchor/control/langgraph_adapter.py`, `anchor/generate/prompts.py`, `anchor/generate/sanitizer.py`, `anchor/generate/providers.py`, `anchor/generate/cascade.py`, `anchor/generate/verifier.py`
- **Tests:** `tests/unit/test_router.py`, `tests/unit/test_rrf_and_rerank.py`, `tests/unit/test_sanitizer.py`, `tests/control_loop/test_crag_fault_injection.py`, `tests/unit/test_verifier_and_cascade.py`
- **Deliverables:** Rule+classifier adaptive router, zero-download + OpenAI-compat/Ollama/SentenceTransformer embedders & rerankers, parallel hybrid retrieval + RRF + calibrated reranking, CRAG state machine with confidence gate, single batched JSON grader (`fail_open`/`fail_closed`), bounded rewriter, honest degradation, streaming `<think>` sanitizer, provider cascade with circuit breakers & data-policy tags, extractive fallback, claim-citation verifier.

### Task 6: SDK, FastAPI REST/SSE/OpenAI-Compat, FastMCP Server, CLI, JS SDK & Admin Console
- **Files:** `anchor/sdk/engine.py`, `anchor/sdk/client.py`, `anchor/api/app.py`, `anchor/api/routes/*.py`, `anchor/mcp/server.py`, `anchor/cli/main.py`, `sdk/js/`, `console/`
- **Tests:** `tests/integration/test_api_endpoints.py`, `tests/integration/test_openai_compat_and_sse.py`, `tests/integration/test_mcp_and_cli.py`, `tests/e2e/test_end_to_end.py`
- **Deliverables:** Full FastAPI REST + `EventSourceResponse` SSE + OpenAI `/v1/chat/completions`, FastMCP server, Typer CLI (`init`, `serve`, `ingest`, `attach`, `search`, `ask`, `eval`, `autotune`, `rollback`, `mcp`), Python & JS SDKs, and high-craft Admin Console SPA verified in browser/Playwright.

### Task 7: Evaluation Harness, AutoTune v1, Benchmarks, Docs & Examples
- **Files:** `anchor/eval/metrics.py`, `anchor/eval/synthetic.py`, `anchor/eval/runner.py`, `anchor/eval/autotune.py`, `benchmarks/run_benchmark.py`, `benchmarks/datasets/`, `examples/`, `docs/`, `README.md`
- **Tests:** `tests/unit/test_eval_and_autotune.py`, `tests/security/test_adversarial_corpus.py`, `tests/performance/test_latency_and_scale.py`
- **Deliverables:** Lane-aware metrics, synthetic generator with cost estimate, AutoTune v1 Pareto optimizer + τ calibration, CLI `--fail-under` gate, Naive vs Anchor benchmark comparison report with real local numbers, complete documentation & runnable examples.

### Task 8: Final Whole-Suite Verification & Code Review
- **Commands:** `uv run pytest`, `uv run ruff check .`, `node --test sdk/js/test.mjs`, `uv run anchor eval ...`, `uv run python benchmarks/run_benchmark.py`, Playwright Admin Console check.
- **Deliverables:** All checks passing, zero AI debt or skipped assertions, clean verification evidence.
