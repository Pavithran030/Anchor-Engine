# Privacy & Data Governance Policy

This document describes how `anchor-engine` handles user data, telemetry, PII, access control, credentials, and data-subject erasure.

## 1. Zero Phone-Home Telemetry Guarantee

`anchor-engine` collects **no** anonymous usage telemetry, crash reports, analytics pings, or hidden external requests.

- Outbound network connections occur **only** when explicitly configured by the deployer:
  - Remote LLM / embedding API calls (`gemini`, `groq`, `openai_compatible`, `anthropic`) when API keys are supplied.
  - `WebCrawlerConnector` (`source_type="web"`) when given explicit URLs (protected by SSRF validation and `robots.txt` enforcement).
  - OpenTelemetry export only when `FASTAPI_OTEL_AUTO_CONFIGURE=true` and `OTEL_EXPORTER_OTLP_ENDPOINT` are configured.

## 2. Local Persistence & Secrets Handling

- Default persistence writes local SQLite WAL databases (`EmbeddedStore`, `SQLiteAuditLogger`, `EmbeddedCacheBackend`, `SQLitePersistentJobQueue`) under `store.data_dir` (`.anchor_data` by default).
- **Zero `pickle` serialization** is used anywhere in the storage or cache planes.
- `.env` files are loaded with `override=False`, excluded from VCS/package archives, and never echoed in `dump_pipeline_config_yaml()`.
- API keys (such as `GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`) are transmitted strictly in HTTP headers (`x-goog-api-key`, `Authorization: Bearer`, `x-api-key`) and never appended to URL query strings.

## 3. Access Control, Tenant Isolation & Cache Privacy

- Every document, chunk, semantic cache key, and audit record is partitioned by `tenant_id`.
- Access Control Lists (`public`, `restricted` via `allowed_users` / `allowed_roles`, `private`) are enforced inside retrieval queries (`ACL-in-query`), preventing unauthorized chunks from reaching reranking or LLM prompts.
- Semantic cache entries are scoped by `(tenant_id, acl_scope_hash, collection_id, collection_version, index_generation)` so different users or updated ACLs never cross-contaminate cached answers.

## 4. PII Detection & Redaction Controls

- `anchor/security/pii.py` detects emails, SSNs, phone numbers, Luhn-valid payment card numbers, and common API token formats (`sk-...`, `ghp_...`, `AKIA...`).
- Configure `ingestion.pii_mode`:
  - `"redact"` (recommended for shared corpora): replaces detected spans with `[REDACTED_*]` before chunk storage and embedding.
  - `"block"`: rejects documents containing detected PII.
  - `"detect"`: records warnings in `IngestResult.warnings` without altering content.

## 5. Right to Erasure (GDPR Art. 17 / CCPA)

Deployers can remove data at document, source URI, owner (`owner_id`), or collection levels and purge associated semantic cache entries:

- **Python SDK:** `await engine.delete_document(...)`, `await engine.delete_by_owner(...)`, `await engine.erase_owner_data(...)`
- **REST API:** `DELETE /v1/documents/{document_id}` and `DELETE /v1/documents?owner_id=...`
- **Note on Audit Logs:** Deletion actions append a structured erasure event (containing `tenant_id`, `user_id`, `action`, `outcome`, without raw document text) to the audit log. Deployers with retention limits should rotate or purge their `.anchor_data/anchor.db` audit tables on their compliance schedule.

## 6. External LLM Data Egress (`allowed_provider_policies`)

Use `security.allowed_provider_policies` and per-collection `allowed_provider_policies` (`local`, `trusted-cloud`, `public-free-tier`) to ensure sensitive collections only use approved local or enterprise-contracted providers.
