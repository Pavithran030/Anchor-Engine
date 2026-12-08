# Anchor (`anchor-engine`)

**A standalone, drop-in, production-grade hybrid RAG engine with adaptive CRAG control, ACL-in-query security, and built-in privacy/ethics governance.**  
*(Local-first, zero-Docker Python package ready for direct embedding in any Python application.)*

---

## Install & Use in Your Python Package

Install directly from a built wheel, source tree, or PyPI distribution:

```bash
# Default permissive Apache-2.0 compatible install
pip install anchor-engine

# Or install from local release wheel / source repository
pip install dist/anchor_engine-0.1.0-py3-none-any.whl
# pip install .
```

Optional extras:
- `pip install "anchor-engine[qdrant]"` (Apache-2.0) — Qdrant vector store adapter
- `pip install "anchor-engine[redis]"` (MIT) — Redis semantic cache backend
- `pip install "anchor-engine[local-ml]"` (Apache-2.0 / MIT) — local `sentence-transformers` & ONNX embeddings
- `pip install "anchor-engine[postgres]"` (**LGPL-3.0**) — PostgreSQL + `pgvector` store adapter
- `pip install "anchor-engine[pdf-agpl]"` (**AGPL-3.0 / Artifex Commercial**) — optional PyMuPDF backend (default uses permissive BSD-3-Clause `pypdf`)

### Embed Directly in Python (5 Lines)

```python
import asyncio
from anchor import AnchorEngine, Principal

async def main() -> None:
    async with AnchorEngine() as rag:
        await rag.ingest_text(
            "Anchor enforces tenant and ACL predicates inside SQLite FTS5 and dense vector search.",
            display_name="architecture.md",
            visibility="public",
        )
        ans = await rag.answer("How does Anchor enforce ACL isolation?")
        print(ans.answer)
        print("Provider:", ans.provider_used, "Verified:", ans.verified, "Citations:", len(ans.citations))

asyncio.run(main())
```

### API Keys (`.env` Auto-Discovery)

Copy `.env.example` to `.env` in your working directory (or pass `AnchorEngine(env_path=...)`). Anchor automatically detects `GEMINI_API_KEY` and/or `GROQ_API_KEY` (or `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `OLLAMA_MODEL`) and cascades cleanly in `ANCHOR_PROVIDER_PREFERENCE` order (default: `gemini,groq,openai,anthropic,ollama`). Without external keys, retrieval runs 100% locally with grounded verbatim extractive fallback.

### CLI & Packaged Web Console

```bash
anchor serve --host 127.0.0.1 --port 8000   # Starts API + bundled Admin Console UI at http://127.0.0.1:8000/
anchor compliance --strict                   # Runs legal, privacy, security, and ethics preflight checks
anchor ingest ./docs --collection default
anchor ask "How does Anchor work?" --collection default
```

---

## Architecture Highlights

Anchor follows a Hexagonal (Ports & Adapters) architecture separating pure domain contracts from storage, retrieval, control-loop, generation, and delivery surfaces:

- **Storage Plane (`anchor/store/`):**
  - `EmbeddedStore` (default zero-infra local tier): SQLite WAL + **FTS5 persistent BM25** + packed IEEE-754 float32 NumPy dense index (**zero `pickle` deserialization**).
  - Immutable **index generations** (`index_generations`) with atomic `active_generation_id` swap and one-command `rollback`.
  - Per-collection **version fingerprints** (`chunk_count` + SHA-256 of active chunk IDs & ACLs) for scoped cache invalidation.
  - Optional scalable adapters (`PostgresPgvectorStore`, `QdrantStore`) conforming to the same `Store` protocol.
- **Security, Privacy & Compliance (`anchor/security/`):**
  - Mandatory `tenant_id` partitioning across documents, chunks, caches, and audit logs.
  - **ACL-in-query** filtering pushed directly into SQLite FTS5 / dense / Postgres / Qdrant queries.
  - Built-in **PII detection & redaction** (`email`, `ssn`, `phone`, `api_key`, Luhn-valid `credit_card`), prompt-injection sanitization/quarantine, SSRF protection, constant-time admin key verification, HS256 JWT / API key auth, and SQLite audit logs.
  - **GDPR / CCPA Right to Erasure**: `await engine.erase_owner_data(owner_id)` deletes owner documents & chunks, invalidates affected semantic caches, and logs an erasure audit event.
  - **Compliance Preflight**: `evaluate_compliance()` / `anchor compliance` audits licensing, PII gates, ACLs, provider data-egress policies, verification mode, and network exposure.
- **Ingestion Plane (`anchor/ingest/`):**
  - Permissive `pypdf` (BSD-3-Clause) default **3-tier PDF cascade** (`native` -> `layout` -> `ocr` hook), plus DOCX (`defusedxml`), PPTX, XLSX, Markdown (header-aware + intact tables), HTML, CSV, JSON/JSONL, and Python AST parsing.
  - Connectors: `LocalFilesystemConnector`, `GitRepoConnector`, `SQLTableConnector` (`anchor attach`), `robots.txt`-respecting `WebCrawlerConnector`, and `PushApiConnector`.
- **Retrieval & CRAG Control (`anchor/retrieve/`, `anchor/control/`):**
  - **Adaptive Query Router**: `no_retrieval`, `simple`, `complex`, and opt-in `agentic` lanes with exact-identifier detection.
  - Parallel sparse + dense retrieval fused via **Reciprocal Rank Fusion (`k=60`)** and calibrated cross-encoder reranking.
  - Explicit **CRAG State Machine** with confidence gate (`τ`), batched JSON grading, bounded query rewriting, honest `insufficient_context` degradation, and strict claim-citation verification.
- **Integration Surfaces:**
  - Top-level Python SDK (`from anchor import AnchorEngine, AnchorClient, AsyncAnchorClient, PipelineConfig, ...`) with PEP 561 `py.typed`.
  - FastAPI REST + OpenAPI + SSE (`/v1/answer/stream`) + OpenAI-compatible (`/v1/chat/completions`) + packaged Admin Console UI.
  - FastMCP (`MCPServer`) over `stdio` and `streamable-http` (`anchor/mcp/server.py`).
  - Typer CLI (`anchor`) & zero-dependency JS/TS SDK (`sdk/js/`).

---

## Legal, Privacy, Ethics & Release Docs

- **License & Attributions:** [`LICENSE`](LICENSE) (Apache-2.0) | [`NOTICE`](NOTICE) | [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)
- **Privacy & Data Governance:** [`PRIVACY.md`](PRIVACY.md) (Zero phone-home telemetry, `.env` credential hygiene, GDPR erasure)
- **Responsible AI & Ethics:** [`ETHICS.md`](ETHICS.md) | [`MODEL_CARD.md`](MODEL_CARD.md)
- **Security Policy:** [`SECURITY.md`](SECURITY.md)
- **Community & Releases:** [`CONTRIBUTING.md`](CONTRIBUTING.md) | [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) | [`CHANGELOG.md`](CHANGELOG.md)
- **Guides & Examples:** [`docs/quickstart.md`](docs/quickstart.md) | [`examples/pipeline.yaml`](examples/pipeline.yaml) | [`examples/fastapi_attach_app.py`](examples/fastapi_attach_app.py) | [`examples/node_attach.mjs`](examples/node_attach.mjs)
