# Anchor (`anchor-rag`)

**A standalone, drop-in hybrid RAG engine with adaptive CRAG control, ACL-in-query security, and built-in privacy governance.**

Anchor runs with zero infrastructure (SQLite WAL + FTS5 BM25 + an in-memory float32 vector index) and scales out to PostgreSQL/pgvector, Qdrant, and Redis without code changes. It ships as a Python library, a FastAPI server (REST, SSE, OpenAI-compatible chat), a CLI, and an MCP server.

---

## Install

```bash
pip install anchor-rag            # the distribution is anchor-rag; you `import anchor`
```

Optional extras (`pip install "anchor-rag[<extra>]"`):

| Extra | License | Adds |
|---|---|---|
| `postgres` | LGPL-3.0 (psycopg) | `PostgresPgvectorStore` (pgvector HNSW when the extension exists, `real[]` fallback otherwise) |
| `qdrant` | Apache-2.0 | `QdrantStore` (SQLite records + BM25, Qdrant dense index) |
| `redis` | MIT | `RedisCacheBackend` for a shared semantic cache across replicas |
| `local-ml` | Apache-2.0 / MIT | `sentence-transformers` embedders and cross-encoder rerankers |
| `all` | — | `postgres`, `qdrant`, `redis` |
| `pdf-agpl` | AGPL-3.0 / commercial | Optional PyMuPDF backend (the default `pypdf` is BSD-3-Clause) |

Python 3.11–3.13 is supported.

---

## Quick start (Python)

```python
import asyncio
from anchor import AnchorEngine, PipelineConfig, Principal

async def main() -> None:
    cfg = PipelineConfig()
    cfg.ingestion.pii_mode = "redact"

    async with AnchorEngine(config=cfg) as rag:
        await rag.ingest_text(
            "Anchor enforces tenant and ACL predicates inside sparse and dense search.",
            display_name="architecture.md",
            owner_id="alice",
            visibility="restricted",
            allowed_roles=["eng"],
        )

        caller = Principal(tenant_id="default", user_id="bob", roles=["eng"])
        ans = await rag.answer("How does Anchor enforce ACL isolation?", principal=caller)
        print(ans.answer, ans.verified, len(ans.citations))

        # GDPR / CCPA right to erasure: every index generation, the semantic cache,
        # and the data subject's identity in the audit log (pseudonymized).
        await rag.erase_owner_data("alice")

asyncio.run(main())
```

---

## Run the server

```bash
anchor init --dir .                         # writes pipeline.yaml and .anchor_data/
anchor ingest ./docs --collection default
anchor serve                                # http://127.0.0.1:8000  (console at /, OpenAPI at /docs)
```

### Authentication (fails closed)

| Mode | How | Identity comes from |
|---|---|---|
| API keys | `ANCHOR_API_KEYS="key:tenant:user:role1,role2;key2:..."`, header `X-API-Key` | the key's entry |
| JWT (HS256) | `ANCHOR_JWT_SECRET` (≥ 32 bytes), header `Authorization: Bearer …` (`sub`, `tenant_id`, `roles`, `exp` required) | token claims |
| Operator | `ANCHOR_ADMIN_KEY`, header `X-Admin-Key` | grants tenant admin; required for `/v1/admin/*` and `/metrics` |
| Local development | `anchor serve` on a loopback address with **no** keys configured, or `ANCHOR_ALLOW_ANONYMOUS=1` | `X-Tenant-Id` / `X-User-Id` / `X-Roles` headers (never grants admin) |

Anonymous mode is switched off automatically as soon as any API key or JWT secret exists, and `anchor serve --host 0.0.0.0` refuses to start anonymously.

### Authorization model

* Every `/v1` call is scoped to the caller's tenant; reads are filtered by document ACLs inside the query.
* Ingested documents are owned by the caller. Only the owner or a tenant admin (an `admin` role credential or the admin key) can overwrite, re-permission, or delete a document.
* Collection settings, rollbacks, source connectors, job retries, `/v1/metrics`, and AutoTune need tenant admin.
* Eval runs are stored per tenant, and non-admin eval items always run as the caller (items cannot impersonate another user or role).

### Connectors over the API

Server-side connectors are opt-in through `security.sources` in `pipeline.yaml`:

```yaml
security:
  sources:
    allowed_types: [push, web]            # add filesystem / git / sql_table deliberately
    filesystem_roots: [/srv/corpus]       # filesystem & git sources must live under these
    sql_dsns: ["sqlite:////srv/app.db"]   # exact DSNs sql_table sources may use
    web_allowed_domains: [docs.example.com]
```

Web fetches are HTTPS-only, never follow redirects, are pinned to a validated public IP (DNS-rebinding safe), honour `robots.txt`, and are size-capped.

---

## Scaling out

```yaml
store:
  backend: postgres                       # embedded | memory | postgres | qdrant
  dsn: postgresql://anchor@db/anchor
cache:
  backend: redis                          # auto | memory | embedded | redis
  redis_url: redis://cache:6379/0
```

`backend: qdrant` takes `store.url` (`http://qdrant:6333`, or `:memory:` for tests). Every backend passes the same conformance suite (`tests/contract`), including erasure and ACL changes that apply to every index generation.

Performance of the embedded store (3,000 documents, 384-d vectors, this release vs the previous commit):

| Operation | Before | After |
|---|---|---|
| Ingest 3,000 documents | 110 s | 2.3 s |
| Dense search (avg) | 144 ms | 18 ms |
| BM25 search (avg) | 10.6 ms | 6.1 ms |
| 100 concurrent dense queries | 14.4 s | 3.0 s |

---

## Automatic `.env` provider discovery

Copy [`.env.example`](.env.example) to `.env` in the working directory. Anchor loads only that file (never parent directories), with `override=False`, and cascades across whichever providers have keys, in `ANCHOR_PROVIDER_PREFERENCE` order (default `gemini,groq,openai,anthropic,ollama`).

* Providers are tagged with a data policy (`local`, `trusted-cloud`, `public-free-tier`). Free API tiers may use prompts for training: tag them with e.g. `GEMINI_DATA_POLICY=public-free-tier` so policy-restricted collections never send data there.
* With no provider keys, retrieval still works and answers fall back to verbatim, cited excerpts.

---

## CLI

```bash
anchor compliance --strict                     # legal, privacy, security & ethics preflight
anchor ingest ./docs --visibility restricted --roles eng --owner alice
anchor attach sqlite:///./app.db --table articles --text-cols title,body --acl-col org_id
anchor search "hybrid RRF" --user bob --roles eng
anchor ask "How does Anchor handle ACL filtering?"
anchor eval --set golden.jsonl --fail-under recall@20=0.85
anchor autotune --set golden.jsonl --corpus ./docs --out tuned.yaml
anchor rollback --collection default
anchor purge-generations --collection default --keep 1
anchor erase alice --tenant default            # right to erasure
anchor mcp --tenant default --user agent --roles eng            # stdio MCP server
anchor mcp --transport streamable-http --port 8001              # requires API keys / JWT
```

---

## Security notes

* No `pickle` anywhere; SQL is parameterized; metadata filter keys are allow-listed.
* Uploads are size-checked before parsing; Office files are screened for zip bombs.
* Strict claim verification buffers streamed answers and abstains instead of streaming unsupported claims. Markdown images and secret-bearing URLs are stripped from model output (streaming included).
* Per-credential token-bucket rate limiting on `/v1/*` (`security.rate_limit`).
* Security headers (CSP, frame denial, COOP/CORP, HSTS on HTTPS) are applied without buffering SSE streams.

See [`SECURITY.md`](SECURITY.md) for the threat model and how to report vulnerabilities.

---

## Development

```bash
uv sync
uv run ruff check anchor tests
uv run mypy
uv run pytest
uv build
```

Optional backend suites: `uv run --with qdrant-client pytest tests/contract` (Qdrant local mode) and `ANCHOR_TEST_POSTGRES_DSN=postgresql://… uv run --with "psycopg[binary,pool]" pytest tests/contract`.

---

## Legal, privacy & ethics

* License: [`LICENSE`](LICENSE) (Apache-2.0) · [`NOTICE`](NOTICE) · [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)
* Privacy: [`PRIVACY.md`](PRIVACY.md) · Responsible AI: [`ETHICS.md`](ETHICS.md), [`MODEL_CARD.md`](MODEL_CARD.md)
* Community: [`SECURITY.md`](SECURITY.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) · [`CHANGELOG.md`](CHANGELOG.md)
