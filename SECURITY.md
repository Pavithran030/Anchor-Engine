# Security Policy

## Supported Versions

Security fixes are made for the latest `0.x` release of `anchor-rag`.

## Reporting a Vulnerability

Please do **not** open public GitHub issues for security vulnerabilities (ACL bypasses, cross-tenant leakage, prompt-injection bypasses, SSRF, or unsafe deserialization).

Report vulnerabilities privately to the maintainers with:
1. A clear description of the vulnerability and trust boundary crossed.
2. Minimal reproduction steps or failing test case.
3. Affected version / commit SHA and configuration.

We aim to acknowledge reports within 48 hours and issue fixes with regression tests before public disclosure.

## Threat Model

Trust boundaries Anchor defends:

| Boundary | Control |
|---|---|
| Unauthenticated network clients | Fail-closed auth (API keys, HS256 JWT with `exp`), admin key for operator routes, rate limiting |
| Tenant ↔ tenant | `tenant_id` from credentials only; partitioned storage, cache keys, jobs, sources, eval runs, audit |
| User ↔ user within a tenant | ACL-in-query (sparse + dense + Qdrant/pgvector filters) plus a Python re-check; owner/admin-only writes |
| Document content → LLM | Untrusted-context delimiting, injection sanitize/quarantine gate, source shielding |
| LLM output → user | Strict claim verification (buffered streaming), exfiltration URL/image stripping, `<think>` removal |
| Server → network/filesystem | Admin-only connectors behind `security.sources` allow-lists; DNS-pinned HTTPS fetches without redirects; size caps |
| Parsers | Size limit before parsing, zip-bomb screening, `defusedxml`, no `pickle` |

Out of scope: an operator who holds `ANCHOR_ADMIN_KEY` or filesystem access to the data directory, and semantic (non-pattern) prompt injection. The verifier and injection scanner are lexical heuristics that reduce risk; they don't eliminate it.

## Deployment Checklist

1. Set `ANCHOR_API_KEYS` and/or `ANCHOR_JWT_SECRET` (≥ 32 random bytes) and a long `ANCHOR_ADMIN_KEY`.
2. Run `anchor compliance --strict --host <bind-host>` and resolve every finding.
3. Terminate TLS in front of Anchor and pass `--proxy-headers` only behind a trusted proxy.
4. Keep `security.sources.allowed_types` minimal.
5. Schedule `anchor purge-generations` and audit-log retention according to your policy.

## Built-in Security Controls

- Mandatory `tenant_id` partitioning across storage, indexes, cache, jobs, sources, and audit logs.
- ACL-in-query filtering inside sparse and dense retrieval paths, plus owner/admin write authorization.
- Scoped semantic cache keys (`tenant_id`, `acl_scope_hash`, `collection_version`, `index_generation`); scopes cannot be narrowed.
- Zero `pickle` deserialization anywhere in storage or cache layers.
- Constant-time API key and admin key verification (`hmac.compare_digest`).
- Provider data-policy tags (`local`, `trusted-cloud`, `public-free-tier`) preventing accidental egress.
- Untrusted-context prompt delimiting, ingestion injection/PII gates, SSRF protection with DNS pinning, and source shielding.
