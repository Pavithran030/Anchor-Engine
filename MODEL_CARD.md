# Anchor RAG System & Model Card

## Overview

`anchor-engine` is a hybrid Retrieval-Augmented Generation (RAG) orchestration engine combining sparse BM25 (`SQLite FTS5`), dense vector search (`anchor-hash-384` local default or pluggable embedders), Reciprocal Rank Fusion (`k=60`), calibrated reranking, adaptive CRAG routing/grading, and claim-citation verification.

## Components & Capabilities

| Component | Default Implementation | External Dependencies / Data Flow |
|---|---|---|
| Dense Embedder | `anchor-hash-384` (deterministic signed-hash n-gram + token projection) | 100% local, zero network calls. Optional `GeminiEmbedder` / `OpenAICompatibleEmbedder` / `SentenceTransformersEmbedder` |
| Sparse Index | SQLite FTS5 BM25 (`EmbeddedStore`) | Local SQLite WAL file (`.anchor_data/`), zero `pickle` |
| Reranker | `lexical-calibrated-v1` | 100% local, zero network calls |
| Query Router | Heuristic + identifier classifier (`no_retrieval`, `simple`, `complex`, opt-in `agentic`) | 100% local |
| Answer Generator | Configurable cascade (`gemini`, `groq`, `openai_compatible`, `anthropic`, `ollama`) + verbatim `extractive_fallback` | Sends retrieved context + query only to policy-approved configured providers |
| Verifier | `ClaimCitationVerifier` (`mode: strict`, `on_unsupported: abstain`) | 100% local rule/lexical citation overlap check |

## Known Limitations & Failure Modes

1. **Default Hash Embedder (`anchor-hash-384`):** Optimized for zero-dependency offline reproducibility and multi-word overlap, not deep cross-lingual semantic synonyms. Configure a dense semantic embedder (`gemini` or `sentence_transformers`) when semantic paraphrase recall is critical.
2. **Regex PII & Injection Scanners:** Rule-based scanners detect standard patterns (emails, US SSNs, phone numbers, Luhn credit cards, `sk-`/`ghp_`/`AKIA` tokens, common injection phrases) and may miss domain-specific identifiers or novel obfuscations. Pair with `injection_mode: sanitize`, `shield_sources: true`, and ACL isolation.
3. **Lexical Claim Verification:** `ClaimCitationVerifier` validates lexical/citation support against retrieved chunks; it cannot verify external world facts beyond the indexed corpus or catch subtle numerical reasoning errors performed by upstream LLMs.
4. **Upstream LLM Bias & Refusals:** When connected to Gemini, Groq, OpenAI, or Anthropic, generated prose inherits the safety filters, biases, and rate/context limits of the selected model.

## Evaluation & Fairness Recommendations

- Evaluate against domain-representative golden datasets (`anchor eval --set golden.jsonl --fail-under recall@20=0.85,router_acc=0.90`) across distinct user ACL/role slices.
- Periodically audit `AnchorEngine` audit logs (`/v1/admin/audit`) and traces (`/v1/admin/traces`) for abstention rate (`degraded`) imbalances across tenant groups or document types.
