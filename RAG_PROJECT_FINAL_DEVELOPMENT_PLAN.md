# Anchor: Final Development Plan
### A standalone, drop-in, production-grade RAG engine
*(Working name: **Anchor**. This version merges the original Anchor plan with the Lexicon AI architecture.)*

Version 2.0 | December 2026

---

## 0. Vision

Most RAG tooling is either a **framework you assemble** (LangChain, LlamaIndex, Haystack) or a **full application you adopt wholesale**. Neither suits a team that already has a product and only wants *reliable, grounded retrieval and answers inside it*.

**Anchor is a self-contained RAG engine that ships as one deployable unit and attaches to an existing project in minutes**, on a laptop, a VM, or any cloud. It combines:

- the **retrieval quality stack** that is now standard in production (hybrid search, fusion, cross-encoder reranking),
- the **self-correcting, cost-aware control loop** proven in Lexicon AI (adaptive lanes, confidence-gated grading, bounded query rewriting, honest degradation),
- the **resilience features** Lexicon AI validated (multi-provider fallback, extractive fallback, never-500 policy),
- and the **product features** that make it embeddable (multi-tenancy, ACL-aware retrieval, connectors, MCP/REST/OpenAI-compatible APIs, built-in evaluation and auto-tuning).

> Design principles: **Attach, don't rebuild. Cheapest path that meets quality. Fail gracefully, never silently. Measure everything.**

---

## 1. What we take from Lexicon AI (and what we change)

### 1.1 Adopted as-is or nearly as-is

| Lexicon AI idea | Why it is kept | Where it lands in Anchor |
|---|---|---|
| Parallel **BM25 + dense** retrieval fused with **RRF (k=60)** | Right default; no score calibration needed | Retrieval core (§5.3) |
| Local **cross-encoder reranker** on the fused pool | Largest precision gain per unit cost | Retrieval core (§5.3) |
| **Three-lane adaptive router** (`no_retrieval` / `simple` / `complex`) with lane-specific top-k | Big latency and cost win; avoids running the heavy path for greetings or single-fact lookups | Query router (§5.2) |
| **Confidence gate**: skip LLM grading when top rerank score is high | Removes most grader LLM calls | CRAG controller (§5.4) |
| **Single batched structured grading call** instead of N calls | Fewer calls, no thread/connection storms | CRAG controller (§5.4) |
| **Bounded query rewriting** (max attempts) with **honest degradation** ("insufficient context") | Guarantees termination; avoids confabulation | CRAG controller (§5.4) |
| **Fail-open grading** if the grader errors | Never lose good context due to a formatting glitch | CRAG controller, now **configurable** (§5.4) |
| **Corpus-version-invalidated semantic cache**; no caching of multi-turn or error/fallback answers; LRU cap | Correctness-first caching | Cache layer (§5.6), upgraded to per-scope versions |
| **Multi-provider fallback cascade** with dedicated key validation, per-call timeout, total wall-clock budget | Survives 429/5xx/outages | Generation layer (§5.7) |
| **Extractive grounded fallback** (verbatim top chunks with citations) when all providers fail | The endpoint never returns an unhandled 500 | Generation layer (§5.7) |
| **Source shielding** (internal paths masked as "Document N") and **reasoning-tag sanitization** (`<think>`) | Security and output hygiene | Generation layer (§5.7) |
| Context treated as **untrusted data** in the system prompt | Prompt-injection resistance | Security (§7) |
| **3-tier PDF cascade** (native → PyMuPDF → local OCR) | Robust ingestion of scanned/odd PDFs | Ingestion (§5.1) |
| **Header-aware Markdown chunking**, then recursive split | Preserves section context | Ingestion (§5.1) |
| **Deterministic chunk IDs** (SHA-256 of source, page, position, text) | Idempotent re-ingestion, no duplicate embeddings | Ingestion (§5.1) |
| **Atomic index swap** and **corpus fingerprint** | Readers never see a half-built index | Index generations (§5.5) |
| **SSE streaming** with pipeline `step`, `token`, `done` events | Great UX and debuggability | API (§6) |
| **Background model warm-up** at startup | Removes cold-start latency | Runtime (§8) |
| Constant-time admin-key check, security headers, ingest locking | Baseline hardening | Security (§7) |
| **Lane-aware RAGAS evaluation harness** | Quality tracked per lane | Evaluation (§9) |

### 1.2 Upgraded or changed (and why)

These are limits of the Lexicon design as documented, once the goal becomes "embeddable by anyone, at any scale":

| Lexicon AI choice | Limitation for a drop-in product | Anchor change |
|---|---|---|
| BM25 held **in memory**, serialized as a pickle, rebuilt from the full corpus | Memory grows with corpus; rebuild cost grows; pickle is a security and portability risk; not shareable across processes | **Persistent sparse index** (Postgres full-text / Tantivy / Qdrant sparse vectors) behind a `Store` interface, updated incrementally |
| Single-process `threading` locks | Breaks with multiple workers/pods | Job queue + DB-level locks/advisory locks; stateless API pods |
| Embedded ChromaDB only | Fine for local; limited for multi-tenant, HA, scale | **Storage adapters**: embedded tier (Lexicon-style, zero infra), Postgres+pgvector, Qdrant |
| Cache invalidated **globally** on any corpus change | One upload wipes everyone's cache; no tenant isolation | Cache keyed by **(tenant, ACL scope, collection version, normalized query)**; invalidate only the affected collection |
| Cache has no permission awareness | Could leak answers across users with different access | ACL scope is part of the key; permission-sensitive answers are cached per scope only |
| **Regex/word-count router** | Brittle across domains and languages | Rules first (cheap, deterministic), then optional small classifier; router accuracy is **measured** and tuned in AutoTune |
| Fixed **0.60 confidence threshold** | Rerank score scales differ by model; a fixed constant will not transfer | Normalize scores (sigmoid/calibration) and **calibrate the threshold per collection** from the eval set |
| Fail-open grading always | Can pass irrelevant chunks to generation in sensitive domains | Policy per collection: `fail_open` (default) or `fail_closed` |
| LangGraph as a hard dependency | Heavy dependency for an embeddable engine | Small **internal state-machine** with the same node semantics; optional LangGraph adapter for those who want it |
| Chunk size 512 characters, fixed | May fragment context for some corpora | Chunking strategy is configurable and **AutoTune-searchable**; parent-child retrieval added |
| Faithfulness described as "mathematically traceable" | Overclaims; LLM-judged metrics are estimates | Report faithfulness as an estimated metric, plus claim-level **citation verification** for runtime protection |
| Latency/cost table from a design document | Unverified figures | Treated as **targets**; reproduced via the benchmark suite on public and customer datasets |
| Single-user, no tenancy | Not embeddable in multi-user products | Tenant ID and ACLs at every layer (§7) |

---

## 2. Goals, non-goals, metrics

### 2.1 Goals
- First grounded answer inside an existing app in **under 30 minutes**.
- Works **offline/air-gapped** (local models) or with any hosted provider.
- Runs on **any cloud or bare metal** (Docker, Compose, Helm, Terraform).
- **Cheapest-path routing**: simple queries must not pay for complex-query machinery.
- **Measured quality** via built-in evaluation, with CI gates.
- Safe by default: tenant isolation, ACL-in-query, injection defenses, audit.

### 2.2 Non-goals (v1)
- A full chat product (only a minimal admin console).
- A general-purpose agent framework.
- Training foundation models.

### 2.3 Target metrics (to validate, not promises)

| Area | Metric | v1 target |
|---|---|---|
| Quality | Recall@20 / nDCG@10 vs. dense-only baseline | Higher on all reference datasets |
| Quality | Estimated faithfulness (judge-based) + citation verification pass rate | >= 0.90 |
| Cost | Mean LLM calls per query vs. fixed CRAG baseline | >= 50% reduction on a mixed workload |
| Latency | p95 retrieval + rerank (single node, 1M chunks) | < 300 ms |
| Latency | Cache hit | < 50 ms |
| Latency | p95 first token (simple lane) | < 1.5 s |
| Reliability | Unhandled 5xx on answer endpoint | 0 (degrade instead) |
| DX | Install to first answer | < 30 min |

---

## 3. Users and use cases

1. **Product engineer** adding "ask your data" to an existing SaaS.
2. **Platform/ML engineer** running a governed multi-tenant retrieval service.
3. **Solo developer/researcher** wanting a private local knowledge base.
4. **Regulated organization** needing on-prem or air-gapped (healthcare, finance, government).

Use cases: support KB, policy/HR search, codebase Q&A, contract/document review, catalog search, clinical/administrative documentation search, research assistants.

---

## 4. Architecture overview

```
                  ┌────────────────────────────────────────────────────────┐
 Surfaces         │ REST │ SSE stream │ gRPC │ OpenAI-compatible │ MCP │ SDK │
                  └──────────────────────────┬─────────────────────────────┘
                                             │ AuthN/Z, rate limits, tenant + ACL context
                  ┌──────────────────────────▼─────────────────────────────┐
 Query plane      │ 1. Semantic cache gate  (scope + collection-version keyed)
                  │ 2. Adaptive router      → no_retrieval | simple | complex | agentic(opt-in)
                  │ 3. Retrieval            → sparse ∥ dense (∥ multi-vector) → RRF
                  │      (ACL + metadata filters pushed into every retriever)
                  │ 4. Cross-encoder rerank → lane-specific top-k
                  │ 5. Confidence gate      → bypass grading OR batched LLM grading
                  │ 6. CRAG loop            → bounded query rewrite → retrieve again
                  │ 7. Grounded generation  → provider cascade → extractive fallback
                  │ 8. Verifier             → claim↔citation check, abstain policy
                  │ 9. Cache write + SSE stream + audit
                  └──────────────────────────┬─────────────────────────────┘
                                             │
                  ┌──────────────────────────▼─────────────────────────────┐
 Storage plane    │ Chunk/metadata store │ Dense index │ Sparse index │ Blob │ Cache │
                  └──────────────────────────▲─────────────────────────────┘
                                             │
                  ┌──────────────────────────┴─────────────────────────────┐
 Ingestion plane  │ Connectors → Parsers (3-tier PDF + OCR) → Cleaner → Chunker
                  │ → Contextualizer → Embedder(s) → Indexer (generations)
                  └────────────────────────────────────────────────────────┘
 Cross-cutting:   Eval + AutoTune │ OpenTelemetry │ Audit log │ Admin console │ Config-as-code
```

### 4.1 Key decisions

| Decision | Choice | Rationale |
|---|---|---|
| Footprints | **Embedded**, **single-node**, **scalable** tiers from one codebase | Embedded tier preserves Lexicon's zero-infra experience; same API scales up |
| Language | Python (FastAPI, asyncio); Rust extensions only for profiled hot paths | Ecosystem for parsers/models; avoid premature optimization |
| Control loop | Internal explicit state machine (nodes: route, retrieve, grade, rewrite, generate, verify) | Same semantics as Lexicon's graph, fewer dependencies, easy tracing; optional LangGraph adapter |
| Stores | `Store` interface; adapters: Embedded (SQLite/DuckDB + embedded ANN + BM25), Postgres+pgvector, Qdrant | Match scale and ops maturity |
| Config | Declarative, versioned YAML ("pipeline-as-code") | Reproducible, reviewable, CI-friendly |
| Index lifecycle | Immutable **generations** + alias swap | Generalizes Lexicon's atomic swap to zero-downtime reindex and rollback |
| Tenancy | Tenant ID as mandatory partition key | Isolation by construction |
| Telemetry | OpenTelemetry spans per node | Debuggable pipeline |

---

## 5. Component design

### 5.1 Ingestion plane

**Connectors:** filesystem, S3/GCS/Azure Blob, Postgres/MySQL (table to documents; CDC where possible), Git, Confluence/Notion/SharePoint/Drive, web crawler, push API/webhook.

**Parsing (from Lexicon, extended):**
1. Native text extraction (fast path).
2. Low-level parser for non-standard font encodings.
3. Local OCR (rendered page images, ONNX-accelerated) for scanned PDFs.
4. Plus: DOCX/PPTX/XLSX, HTML, notebooks, code (AST-aware), optional audio ASR.
5. Table-aware extraction so tables stay intact as units.

**Chunking:**
- Markdown/HTML: split on header hierarchy first, then recursive split (Lexicon approach).
- Prose: sentence-aware separators with configurable size/overlap.
- Optional **parent-child**: match on small chunks, read the larger parent.
- Optional **contextualization**: a short situating summary (title, section, doc gist) prepended before indexing; cached by content hash; cost-capped.

**Identity and idempotency:**
- Deterministic chunk ID = hash(source, page/section, position, text). Re-ingesting unchanged content produces no new embeddings.
- Only changed chunks are re-embedded; deletions propagate with tombstones; ACL changes re-evaluated without re-embedding.

**Quality gates:** dedupe, language detection, size/type limits, PII detection hooks, poisoning heuristics.

### 5.2 Adaptive query router

Lanes (from Lexicon, with one addition):

| Lane | Typical queries | Retrieval | Grading | LLM calls |
|---|---|---|---|---|
| **cache** | Repeated or paraphrased question | none | none | 0 |
| **no_retrieval** | Greetings, "what can you do?" | none | none | 1 |
| **simple** | Single fact lookup, exact identifiers | hybrid, small k | confidence-gated | 1 (usually) |
| **complex** | Comparison, multi-part, reasoning, long queries | hybrid, larger k, transforms | confidence-gated + batched grading | 2-3 |
| **agentic** (opt-in) | Open-ended research needing multiple retrievals/tools | iterative, budgeted | per-step | variable |

Routing method:
1. **Rules** (regex, length, comparison markers, identifier patterns) for deterministic, zero-cost classification.
2. Optional **small classifier** for ambiguous cases or other languages.
3. Router accuracy is a tracked eval metric; misroutes are logged and fed back into tuning.
4. Exact-identifier queries skip query expansion (expansion adds noise there).

### 5.3 Retrieval core

1. Run **sparse** and **dense** retrieval in parallel (default 20 candidates each; configurable). Optional **multi-vector** arm in advanced mode.
2. Apply **ACL and metadata filters inside each retriever** (never as a post-filter).
3. Fuse with **Reciprocal Rank Fusion**: score(d) = sum over arms of 1 / (rank + k), k = 60 by default, weights tunable.
4. **Cross-encoder rerank** the fused pool (local default; hosted optional); normalize scores to a calibrated 0-1 scale.
5. Truncate to lane-specific top-k (defaults: simple 3, complex 5; AutoTune can change them).
6. Deterministic tie-breaking so results are reproducible.
7. Context builder: parent/sibling expansion, dedupe, token budget, optional compression, stable source ordering.

### 5.4 CRAG controller (confidence-gated, bounded, honest)

```
route → retrieve → rerank → confidence_gate
          confidence_gate:
            top calibrated score ≥ τ  → generate           (no grader LLM call)
            top score < τ             → batched_grade
          batched_grade:
            ≥ 1 relevant              → generate with relevant chunks only
            0 relevant & retries < N  → rewrite_query → retrieve (loop)
            0 relevant & retries = N  → honest degradation ("insufficient context")
          grader error/invalid JSON   → policy: fail_open (default) | fail_closed
```

Rules:
- **τ (confidence threshold) is calibrated per collection** from the eval set, not hard-coded.
- **One batched structured-output call** grades all chunks together; robust JSON extraction (balanced-brace parser plus schema validation, using provider-native structured output when available).
- **Max rewrites N** (default 3) guarantees termination; the simple lane never loops.
- **Query rewriter** strips conversational noise, isolates entities, adds keyword variants; rewrite history is kept in the trace.
- **Honest degradation** is a first-class outcome with its own message and metric, not an error.

### 5.5 Storage and index lifecycle

- **Single source of truth** for chunks and metadata; sparse and dense indexes are derived from it (avoids the "split-brain" Lexicon also guards against).
- **Index generations:** every (re)index builds a new immutable generation; an alias is swapped atomically; rollback is one command. This replaces in-process lock swapping with a mechanism that works across processes.
- **Collection version fingerprint** (count + hash of chunk IDs, per collection) drives cache invalidation, replacing the global corpus hash.
- **Embedded tier:** SQLite/DuckDB + embedded ANN + persistent BM25, all in one data directory, no external services.
- **Scalable tier:** Postgres+pgvector or Qdrant; stateless API pods; worker pool; queue.

### 5.6 Semantic cache

- **Key:** (tenant, ACL scope, collection version, index generation, normalized query).
- **Lookup order:** exact match, then embedding similarity (default >= 0.95, tunable per collection).
- **Never cache:** multi-turn answers (history-dependent), error or fallback answers, truncated streams, extractive-fallback outputs, answers from `fail_open` grading when flagged low confidence.
- **Eviction:** LRU with a size cap and TTL; optional shared backend (Redis) for multi-pod.
- **Invalidation:** only the collection(s) whose version changed, not the whole cache.
- **Observability:** hit rate, saved calls, staleness incidents.

### 5.7 Generation and resilience

**Prompting:** strict grounding; context supplied as untrusted data; structured citations (chunk IDs mapped to source spans).

**Source shielding:** prompts refer to "Document 1..N"; the API maps back to display names and permitted links only.

**Output hygiene:** strip reasoning traces (`<think>...</think>`) in both buffered and streaming modes; enforce citation format; truncate-safe streaming.

**Provider cascade (from Lexicon, generalized):**
- Ordered list in config: primary, then fallbacks (hosted APIs, gateways, local Ollama/vLLM).
- **Per-provider key validation** so shared or missing keys never trigger guaranteed 401s.
- **Per-call timeout** and **total wall-clock budget** (defaults 30 s / 90 s).
- **Retry policy:** backoff on 429/5xx/timeouts; circuit breaker per provider with cool-down.
- **Data-policy tags per provider** (e.g., `local`, `trusted-cloud`, `public-free-tier`) so sensitive collections can never fall back to a non-approved provider. *(New: Lexicon's cascade does not distinguish this.)*
- **Last resort: extractive grounded fallback** (top chunks verbatim with citations), so the answer endpoint **never** returns an unhandled 500.

**Verifier (new):** after generation, check claims against cited chunks; on unsupported claims regenerate once or abstain, per policy.

### 5.8 Optional advanced modules (opt-in, benchmark-gated)
- **Multi-vector / late interaction** (ColBERT-style) retriever.
- **Visual document retrieval** (ColPali-style) for table/figure-heavy PDFs.
- **GraphRAG** for multi-hop corpora.
- **Agentic mode** with tool allowlist, step budget, and trace replay.
- **Embedding/reranker fine-tuning** from feedback logs.

Each ships only with a benchmark showing when it helps and when it does not.

---

## 6. Integration surfaces

| Mode | How | Best for |
|---|---|---|
| In-process SDK | `pip install anchor`, `npm i @anchor/sdk`, Go/Java later | Prototypes, scripts, serverless |
| REST + OpenAPI | `/v1/search`, `/v1/answer`, `/v1/documents` | Any language |
| **SSE streaming** | `event: step`, `event: token`, `event: done` (answer, citations, lane, timings) | Chat UIs (Lexicon-style) |
| OpenAI-compatible | `/v1/chat/completions` with retrieval injected | Apps already calling an LLM: change base URL only |
| MCP server | stdio and HTTP/SSE | Agents, IDEs |
| Sidecar + DB attach | `anchor attach postgres://... --table X --text-cols a,b --acl-col org_id` | Existing relational products |

**Endpoints:** collections, documents, sources, search, answer, chat/completions, eval/runs, autotune, jobs, admin (index reset, logs, with admin key), `/healthz`, `/metrics`.

**Contract rules:** versioned API; additive changes within a major version; every response carries `trace_id`, `lane`, and `index_generation`.

### 6.1 Pipeline config sketch

```yaml
version: 1
collection: support-kb
ingestion:
  pdf: {cascade: [native, low_level, ocr], ocr_dpi: 150}
  chunker: {markdown: header_aware, size: 800, overlap: 100, parent_child: true}
  contextualize: {enabled: false}
retrieval:
  router: {mode: rules_then_classifier}
  lanes:
    simple:  {candidates: 20, top_k: 3, grading: confidence_gated}
    complex: {candidates: 30, top_k: 5, grading: confidence_gated_batched, max_rewrites: 3}
  fusion: {type: rrf, k: 60}
  reranker: {model: bge-reranker-base, provider: local, calibrate: true}
  confidence_threshold: auto          # calibrated by AutoTune
  grader_failure: fail_open
cache:
  semantic: {enabled: true, threshold: 0.95, max_entries: 500, scope: [tenant, acl]}
generation:
  providers:
    - {name: primary,  type: openai_compatible, policy: trusted-cloud}
    - {name: fallback, type: openai_compatible, policy: trusted-cloud}
    - {name: local,    type: ollama,            policy: local}
  timeout_s: 30
  total_budget_s: 90
  extractive_fallback: true
  strip_reasoning_tags: true
  verify: {mode: strict, on_unsupported: abstain}
security:
  acl: required
  shield_sources: true
```

---

## 7. Security, privacy, governance

| Risk | Control |
|---|---|
| Cross-tenant leakage | Mandatory tenant key; boundary fuzz tests; optional per-tenant encryption keys |
| Unauthorized exposure | ACL filters **inside** retrieval; ACL-scoped cache keys; ACL-change propagation jobs |
| Prompt injection via documents | Context as untrusted data; delimiting; instruction-stripping heuristics; tool allowlists; output validation; injection test corpus |
| Data egress to providers | Provider data-policy tags; local-only mode; egress allowlist; air-gapped bundle |
| PII | Detect/redact hooks at ingest and answer time |
| Filesystem/structure leakage | Source shielding; permitted-link mapping only |
| Admin abuse | Admin key with constant-time compare, scoped roles, audit; security headers by default (frame denial, no-sniff, strict CORS) |
| Secrets | Env/secret manager; never in logs/config |
| Unsafe artifacts | No pickle or other unsafe deserialization for indexes; signed images, SBOM, dependency scanning |
| Auditability | Immutable log of queries, served chunk IDs, provider used, lane, decision path |
| Erasure/retention | Delete-by-source/user APIs; retention policies (compliance depends on the deployer) |

---

## 8. Runtime and operations

- **Warm-up:** background load of embedding and reranker models at startup; readiness probe reflects warm state.
- **Concurrency:** async I/O; CPU-bound model calls in worker pools; ingestion via job queue with idempotency keys, retries, dead-letter, backpressure.
- **Observability:** OpenTelemetry spans for each node (route, retrieve, rerank, grade, rewrite, generate, verify); metrics for lane distribution, cache hit rate, LLM calls per query, fallback rate, degradation rate, queue depth, cost.
- **SLOs and runbooks:** reindex, rollback generation, provider outage, tenant deletion, key rotation, restore from backup.
- **Cost controls:** per-tenant budgets, model tiering (small model for routing/grading/rewriting, stronger for final answers), contextualization caps.

### Deployment tiers

| Tier | Footprint | Stack |
|---|---|---|
| Embedded | 1 process | SQLite/DuckDB + embedded ANN + BM25, local models optional |
| Single node | 1 VM / Compose | Anchor + Postgres(pgvector) + optional local model server |
| Scalable | Kubernetes | Stateless API pods, worker pool, Qdrant/Postgres HA, Redis/NATS, model servers |
| Air-gapped | Offline bundle | Pre-pulled images + local models, no egress |

---

## 9. Evaluation and AutoTune

**Metrics:** Recall@k, MRR, nDCG@10; reranker lift; faithfulness, answer relevancy, context precision/recall (RAGAS-style, judge-based estimates); citation precision/recall; **router accuracy**; **grader precision/recall**; abstention correctness; per-lane latency, LLM calls, and cost.

**Lane-aware reporting (from Lexicon):** every report is broken down by lane to prove that cheaper lanes cause no quality loss.

**Datasets:** user golden set; synthetic set (single-hop, multi-hop, exact-identifier, unanswerable); public benchmarks for regression; adversarial set (injection, ACL probes, near-duplicates, conflicting docs).

**AutoTune v1:**
1. Sample corpus, generate eval set (cost estimate shown first).
2. Search space: chunk strategy/size/overlap, embedder, fusion weights, candidates, reranker, lane top-k, **confidence threshold τ**, router rules, contextualization on/off.
3. Staged search: coarse on retrieval metrics, fine on generation metrics.
4. Output: Pareto front (quality, latency, cost), recommended YAML, failure examples.

**CI gate:**
`anchor eval --config pipeline.yaml --set golden.jsonl --fail-under recall@20=0.85,faithfulness=0.90,router_acc=0.90`

---

## 10. Repository structure

```
anchor/
├── core/        # domain models, interfaces (Store, Embedder, Reranker, Generator, Connector, Provider)
├── ingest/      # connectors, parsers (3-tier PDF + OCR), chunkers, contextualizer, workers
├── retrieve/    # router, sparse/dense retrievers, RRF, reranker, context builder
├── control/     # CRAG state machine: gate, batched grader, rewriter, degradation
├── generate/    # prompts, provider cascade, circuit breakers, extractive fallback, sanitizers, verifier
├── cache/       # semantic cache, scope/versioning, backends
├── eval/        # metrics, synthetic data, AutoTune, reports
├── security/    # authn/z, ACL compiler, audit, PII, injection defenses
├── api/         # REST, SSE, gRPC, OpenAI-compat, MCP
├── sdk/         # python/ js/ go/ java/
├── store/       # adapters: embedded, pg, qdrant
├── console/     # minimal admin UI (collections, jobs, traces, eval)
├── deploy/      # docker/, compose/, helm/, terraform/{aws,gcp,azure}/, offline-bundle/
├── benchmarks/  # reproducible quality + performance harnesses
├── docs/        # quickstart, concepts, guides, API ref, ADRs
├── examples/    # Django/FastAPI/Node/Spring/Rails integrations
└── tests/       # unit, contract, integration, e2e, security, load, chaos
```

---

## 11. Roadmap

Assumes about 4-6 engineers. The existing Lexicon AI code serves as a **reference implementation**, which shortens Phase 1: its ingestion, hybrid retrieval, reranking, CRAG loop, cache, and provider cascade can be ported behind Anchor's interfaces instead of being redesigned.

### Phase 0: Validation and foundations (Weeks 1-2)
- 10-15 user interviews; confirm the attach-first pain and the differentiators.
- ADRs: language, storage defaults, config format, state-machine vs. LangGraph.
- Reference datasets (2-3 corpora, 100-200 checked questions each) and a naive-RAG baseline.
- **Baseline the Lexicon pipeline** on the same datasets (quality, latency, LLM calls per query).
- **Exit:** decisions recorded; baseline numbers; 3-5 design partners lined up.

### Phase 1: Core MVP, "attach and answer" (Weeks 3-8)
- Core interfaces and plugin system; Embedded store adapter.
- Port from Lexicon: 3-tier PDF + OCR ingestion, header-aware chunking, deterministic chunk IDs, hybrid retrieval + RRF, cross-encoder rerank.
- Router (rules), CRAG controller (confidence gate, batched grader, bounded rewrite, honest degradation).
- Provider cascade with timeouts, total budget, extractive fallback, source shielding, reasoning-tag stripping.
- REST + SSE API, Python SDK, API-key auth, CLI (`init`, `ingest`, `ask`), Docker image.
- Basic eval runner (Recall@k, nDCG, lane-aware RAGAS-style).
- **Exit:** new user gets a cited answer in <30 min; beats naive baseline; matches or beats Lexicon on the reference sets.

### Phase 2: Production hardening (Weeks 9-16)
- **Persistent sparse index** and Postgres/pgvector adapter; Qdrant adapter.
- Multi-tenancy, **ACL-in-query**, audit log, OIDC/JWT.
- **Index generations** with zero-downtime reindex and rollback; per-collection version fingerprints.
- **Scoped semantic cache** (tenant/ACL/collection version), Redis backend.
- Job queue (retries, dead-letter, idempotency), incremental sync + deletions, CDC and SaaS connectors.
- Provider circuit breakers and data-policy tags.
- MCP server, OpenAI-compatible endpoint, gRPC.
- Verifier v1; load, soak, chaos tests; SLO dashboards; quotas.
- **Exit:** SLOs met in a 1M-chunk soak; security review passed; 2 design partners in staging.

### Phase 3: Intelligence and tuning (Weeks 17-24)
- Classifier-assisted router; query transforms (rewrite, decompose, HyDE) behind A/B gates.
- Contextualized chunks (cost-capped, cached); parent-child retrieval; context compression.
- **Synthetic eval generator + AutoTune v1** (including τ calibration and router tuning); CI gate command.
- Admin console: traces, "why was this chunk returned?", eval dashboards, lane analytics.
- **Exit:** AutoTune beats defaults on a customer dataset with a documented report.

### Phase 4: Advanced modules (Weeks 25-34, parallelizable)
- Multi-vector retriever, visual document retrieval, GraphRAG, agentic lane, fine-tuning toolkit, feedback loop.
- **Exit:** each module has an honest benchmark of when it helps.

### Phase 5: Ecosystem and launch (Weeks 35-42)
- Helm (HA), Terraform (AWS/GCP/Azure), air-gapped bundle, signed images, SBOM.
- JS/Go/Java clients; integration examples; migration guides (from LangChain/LlamaIndex pipelines and from Lexicon-style setups).
- Docs site, public benchmark report, threat model, external security audit.
- v1.0 launch; community channels; contribution guide.
- **Exit:** 5+ live deployments; reproducible public benchmarks; v1.0 tagged.

### Phase 6: Post-1.0
Managed-cloud option, plugin marketplace, more connectors, multilingual tuning, on-device models, real-time sources.

---

## 12. Testing strategy

| Layer | What | Tools |
|---|---|---|
| Unit | Chunkers, RRF, router rules, JSON extraction, cache rules, ACL compiler | pytest, hypothesis |
| Contract | Every adapter (Store, Embedder, Reranker, Provider, Connector) passes a shared conformance suite | Adapter test kit |
| Control-loop | Simulated grader/rewriter/provider failures: verify termination, fail-open/closed policy, never-500 | Fault-injection tests |
| Integration | Real Postgres/Qdrant/Redis | testcontainers |
| Quality | Metrics vs. thresholds per lane | Anchor eval in CI |
| Security | Tenant-boundary fuzzing, ACL bypass, injection corpus, cache-leak tests | Custom suites, SAST/DAST |
| Performance | Latency/throughput at 1M and 10M chunks; ingestion soak | k6/Locust + benchmarks |
| Resilience | Kill workers/DB mid-ingest; provider outages; slow models | Chaos scripts |
| Upgrade | Schema/index migrations, generation rollback | Migration tests |

---

## 13. Team and budget

| Role | FTE | Focus |
|---|---|---|
| Tech lead / architect | 1 | Core, storage, API |
| Backend/infra | 2 | Ingestion, retrieval, ops |
| ML/IR engineer | 1 | Eval, AutoTune, rerank/embeddings |
| Security/platform | 0.5-1 | AuthZ, hardening, supply chain |
| DX/docs/frontend | 0.5-1 | SDKs, docs, console |

**Solo builder path:** Phases 0-1 (reusing Lexicon code), then Postgres adapter + ACLs + scoped cache + eval (from Phases 2-3), launch as 0.x; defer Phase 4.

---

## 14. Risks

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Crowded market, weak differentiation | High | High | Validate in Phase 0; lead with attach-first + cost-aware lanes + AutoTune + ACLs; publish honest benchmarks |
| Scope creep (agentic/graph/multimodal) | High | High | Core first; advanced modules opt-in and benchmark-gated |
| Router or threshold misfires on new domains | High | Medium | Calibrate per collection; track router accuracy; safe default to the complex lane when unsure |
| Fail-open grading lets weak context through | Medium | Medium | Per-collection fail-closed option; verifier; abstain policy |
| Cache leaks across scopes | Medium | Critical | Scope in key, leak tests, per-collection invalidation |
| Provider fallback sends sensitive data to a non-approved provider | Medium | Critical | Data-policy tags enforced in the cascade |
| ACL bug leaks data | Medium | Critical | ACL-in-query, fuzzing, external audit |
| Prompt injection via documents | High | High | Untrusted-context handling, test corpus, verification |
| Provider/model churn | High | Medium | Strict adapters, conformance tests |
| Adoption friction from complexity | Medium | High | Embedded and single-node tiers; one-command install |

---

## 15. Licensing and community

- **License:** Apache-2.0 core; optionally separate enterprise extras (SSO, advanced audit).
- **Governance:** public roadmap, ADRs, RFC process for API changes, CODEOWNERS, `SECURITY.md` with disclosure process.
- **Community:** discussions/Discord, good-first-issue labels, adapter and connector contribution guide with the conformance suite.

---

## 16. First 14 days checklist

1. Fix name, license, repo; write ADR-001 (runtime), ADR-002 (storage), ADR-003 (config), ADR-004 (state machine).
2. Assemble reference corpora with 100-200 checked questions each.
3. Run the **naive baseline** and the **Lexicon pipeline** on them; record Recall@k, nDCG, latency, LLM calls per query.
4. Write the OpenAPI spec for `/v1/documents`, `/v1/search`, `/v1/answer` (SSE events included) before the server.
5. Define the `Store`, `Provider`, `Embedder`, `Reranker` interfaces and their conformance tests.
6. Stand up CI with the eval runner and a fault-injection test for the provider cascade.
7. Interview 10 prospective users; log their top 3 integration blockers.

---

## 17. Appendix

### A. Technology shortlist (verify versions at build time)

| Concern | Candidates |
|---|---|
| API | FastAPI, gRPC, FastMCP |
| Stores | Embedded (SQLite/DuckDB + ANN), Postgres + pgvector, Qdrant |
| Sparse | Postgres FTS, Tantivy, Qdrant sparse vectors |
| Embeddings | bge-small/bge-m3, Qwen3-Embedding, gte family, hosted OpenAI-compatible |
| Rerankers | bge-reranker-base / v2-m3, hosted rerankers |
| OCR / parsing | Local ONNX OCR, PyMuPDF, native PDF extractors, python-docx/pptx |
| Model serving | vLLM, Text Embeddings Inference, Ollama |
| Queue/cache | Postgres queue, Redis, NATS |
| Observability | OpenTelemetry, Prometheus, Grafana, Langfuse-style traces |
| Eval | In-house metrics + RAGAS-style judges |
| Infra | Docker, Helm, Terraform, GitHub Actions |

### B. Glossary
- **CRAG:** Corrective RAG; grades retrieval and rewrites the query when context is poor.
- **Confidence gate:** skips LLM grading when the reranker is already confident.
- **Lane:** a pipeline path chosen per query to match cost to difficulty.
- **RRF:** Reciprocal Rank Fusion; merges ranked lists without score normalization.
- **ACL-in-query:** permission filtering during retrieval, not after.
- **Index generation:** immutable versioned index enabling safe re-embedding and rollback.
- **Honest degradation:** explicit "insufficient context" answer instead of a guess.

### C. Provenance and caveats
This plan merges (1) the earlier Anchor plan, informed by 2026 practitioner write-ups and papers on hybrid search, reranking, agentic RAG, GraphRAG, late interaction, and MCP, and (2) the Lexicon AI architecture document supplied by the project owner. Latency, cost-reduction, and quality figures in either source are design targets or unverified claims; Anchor's Phase 0 baseline and benchmark suite exist to produce measured numbers.
