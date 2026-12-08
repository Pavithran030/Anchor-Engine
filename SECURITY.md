# Security Policy

## Supported Versions

Anchor v0.1.x is currently in active local verification prior to v1.0 release.

## Reporting a Vulnerability

Please do **not** open public GitHub issues for security vulnerabilities (ACL bypasses, cross-tenant leakage, prompt-injection bypasses, SSRF, or unsafe deserialization).

Report vulnerabilities privately to the maintainers with:
1. A clear description of the vulnerability and trust boundary crossed.
2. Minimal reproduction steps or failing test case.
3. Affected version / commit SHA and configuration.

We aim to acknowledge reports within 48 hours and issue fixes with regression tests before public disclosure.

## Built-in Security Controls

- Mandatory `tenant_id` partitioning across storage, indexes, cache, and audit logs.
- ACL-in-query filtering inside both sparse and dense retrieval paths.
- Scoped semantic cache keys (`tenant_id`, `acl_scope_hash`, `collection_version`, `index_generation`).
- Zero `pickle` deserialization anywhere in storage or cache layers.
- Constant-time admin key verification (`hmac.compare_digest`).
- Provider data-policy tags (`local`, `trusted-cloud`, `public-free-tier`) preventing accidental egress.
- Untrusted-context prompt delimiting, ingestion injection/PII gates, SSRF protection, and source shielding.
