# Responsible AI & Ethics Guidelines

`anchor-engine` is designed to support transparent, privacy-preserving, grounded retrieval-augmented systems. Deployers using this package in downstream software are expected to follow these ethical safeguards.

## 1. Epistemic Honesty & Anti-Hallucination

- **Grounded Claims Only:** Grounded prompts explicitly mark retrieved documents as untrusted reference excerpts wrapped in delimiters (`shield_sources: true`) and instruct providers not to extrapolate beyond retrieved context.
- **Claim-Citation Verification:** By default (`generation.verify.mode: strict`, `on_unsupported: abstain`), responses with unsupported claims are rejected rather than presented as verified facts.
- **Honest Abstention (`insufficient_context`):** When retrieval yields no relevant authorized evidence (or CRAG grading rejects all candidates after bounded rewrites), Anchor explicitly states that context is insufficient instead of fabricating an answer.
- **Transparent Fallback:** When `extractive_fallback: true` activates during LLM outages, `AnswerResponse.extractive_fallback=True` discloses that output consists of verbatim retrieved excerpts rather than synthesized LLM prose.

## 2. Respect for Content Ownership, Attribution & Copyright

- Every indexed chunk retains `source_uri`, `display_name`, `public_url`, and `section_path`, and generated responses emit structured `citations` (`[Document N]`) so origin sources are traceable and attributable.
- Deployers must only ingest content for which they hold appropriate licenses, rights, or legal basis.

## 3. Ethical Web Crawling (`WebCrawlerConnector`)

- `WebCrawlerConnector` enforces **`respect_robots: bool = True` by default**, validating both target URLs and `/robots.txt` through SSRF protection (`anchor/security/ssrf.py`) before fetching.
- Requests identify themselves honestly via `User-Agent: anchor-engine/<version>` rather than impersonating browsers, and respect `Crawl-delay` directives (up to a bounded ceiling).
- Do not bypass `respect_robots`, paywalls, authentication gates, or anti-bot protections with this connector.

## 4. Untrusted Content & Prompt-Injection Defense

- Retrieved external text may contain adversarial instructions (`ignore previous instructions`, hidden Unicode zero-width characters, HTML comments, control tokens).
- `ingestion.injection_mode` (`sanitize` or `quarantine`) and prompt source shielding protect downstream systems and users from indirect prompt-injection attacks.

## 5. High-Risk Domains & Human Oversight

- Do **not** deploy `anchor-engine` autonomously without human review for medical diagnosis, legal counsel, financial advice, employment/credit decisions, or safety-critical control systems.
- Always surface `AnswerResponse.citations`, `verified`, `degraded`, and `extractive_fallback` metadata to end users so they can verify primary sources.

## 6. Automated Pre-Flight Compliance Check

Run `anchor compliance` (CLI) or `engine.compliance_report()` (Python SDK) before deploying to verify PII, injection, ACL, data-policy egress, CORS, and verification settings.
