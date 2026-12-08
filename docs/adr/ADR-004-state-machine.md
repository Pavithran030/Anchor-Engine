# ADR-004: Internal Explicit CRAG State Machine vs. LangGraph Dependency

- **Status:** Accepted
- **Date:** 2026-12-08
- **Context:** LangGraph introduces a heavy transitive dependency graph and opinionated runtime abstractions for an embeddable RAG engine, while Anchor's query pipeline is a well-defined bounded state machine with strict telemetry, latency budgets, and determinism requirements.
- **Decision:**
  - Implement a lightweight, strongly typed **internal state machine** (`CRAGController` in `anchor/control/state_machine.py`) with explicit state (`QueryState`) and pure async node transitions:
    `cache_gate -> route -> retrieve -> rerank -> confidence_gate -> [batched_grade -> rewrite_query (loop up to max_rewrites)] -> generate -> verify -> cache_write`.
  - Every node emits structured `TraceStep` records (latency ms, decisions, scores, token/LLM call counts) and OpenTelemetry spans, and streams SSE `step` events cleanly.
  - Expose an optional thin adapter (`anchor/control/langgraph_adapter.py`) if callers explicitly want a LangGraph-compatible runnable interface, without making `langgraph` a required dependency.
- **Consequences:**
  - Zero heavy orchestration framework bloat in core installs.
  - Guaranteed termination (`max_rewrites`, `simple` lane loop disabled, `total_budget_s` wall-clock enforcement).
  - Full control over `fail_open` vs `fail_closed` grading semantics, cacheability flags, and honest degradation.
