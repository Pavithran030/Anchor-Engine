# ADR-003: Declarative Pipeline-as-Code Configuration

- **Status:** Accepted
- **Date:** 2026-12-08
- **Context:** Teams attaching Anchor to existing applications need reproducible, reviewable, version-controlled retrieval, ingestion, caching, security, and provider policies. AutoTune also needs a structured configuration format it can read, search, and emit.
- **Decision:**
  - Define a strongly typed **Pydantic v2** configuration schema (`PipelineConfig` in `anchor/core/config.py`) backed by versioned YAML (`version: 1`).
  - Support environment-variable interpolation (`${ENV_VAR}` or `${ENV_VAR:-default}`) ONLY for secrets/endpoints at runtime, never storing raw API keys in YAML or logs.
  - Support per-collection overrides for `confidence_threshold` (`auto` or float in `[0, 1]`), `grader_failure` (`fail_open` | `fail_closed`), `allowed_provider_policies` (`local`, `trusted-cloud`, `public-free-tier`), `verify.mode` (`strict` | `warn` | `off`), and `security.acl` (`required` | `optional`).
- **Consequences:**
  - Invalid pipeline configurations fail fast at startup or CLI `anchor eval` validation with structured field errors.
  - AutoTune emits valid `PipelineConfig` YAML diffs ready for PR review and CI gating.
