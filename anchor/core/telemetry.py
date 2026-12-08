"""OpenTelemetry spans, in-memory trace buffer, and Prometheus metrics registry."""

from __future__ import annotations

import time
from collections import OrderedDict, defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Lock
from typing import Any

from opentelemetry import trace as otel_trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider

from anchor.core.models import Lane, QueryTrace, TraceStep

_DEFAULT_TRACER_INITIALIZED = False


def get_tracer(service_name: str = "anchor-engine") -> otel_trace.Tracer:
    """Return configured OpenTelemetry tracer without forcing external OTLP export."""
    global _DEFAULT_TRACER_INITIALIZED
    if not _DEFAULT_TRACER_INITIALIZED:
        provider = otel_trace.get_tracer_provider()
        if isinstance(provider, otel_trace.ProxyTracerProvider):
            resource = Resource.create({"service.name": service_name})
            otel_trace.set_tracer_provider(TracerProvider(resource=resource))
        _DEFAULT_TRACER_INITIALIZED = True
    return otel_trace.get_tracer(service_name)


@dataclass
class _HistogramBucket:
    count: int = 0
    total: float = 0.0
    min_val: float = float("inf")
    max_val: float = float("-inf")
    values: list[float] = field(default_factory=list)


class MetricsRegistry:
    """Thread-safe metrics collector supporting Prometheus text format and JSON summaries."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._counters: dict[tuple[str, tuple[tuple[str, str], ...]], int] = defaultdict(int)
        self._histograms: dict[tuple[str, tuple[tuple[str, str], ...]], _HistogramBucket] = (
            defaultdict(_HistogramBucket)
        )
        self._gauges: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}

    @staticmethod
    def _freeze_labels(labels: dict[str, str] | None) -> tuple[tuple[str, str], ...]:
        if not labels:
            return ()
        return tuple(sorted((str(k), str(v)) for k, v in labels.items()))

    @staticmethod
    def _format_labels(labels: tuple[tuple[str, str], ...]) -> str:
        if not labels:
            return ""
        parts = [f'{k}="{v}"' for k, v in labels]
        return "{" + ",".join(parts) + "}"

    def inc_counter(self, name: str, labels: dict[str, str] | None = None, value: int = 1) -> None:
        key = (name, self._freeze_labels(labels))
        with self._lock:
            self._counters[key] += value

    def set_gauge(self, name: str, value: float, labels: dict[str, str] | None = None) -> None:
        key = (name, self._freeze_labels(labels))
        with self._lock:
            self._gauges[key] = value

    def observe_histogram(
        self, name: str, value: float, labels: dict[str, str] | None = None
    ) -> None:
        key = (name, self._freeze_labels(labels))
        with self._lock:
            bucket = self._histograms[key]
            bucket.count += 1
            bucket.total += value
            bucket.min_val = min(bucket.min_val, value)
            bucket.max_val = max(bucket.max_val, value)
            if len(bucket.values) < 2000:
                bucket.values.append(value)

    def render_prometheus(self) -> str:
        """Render all counters, gauges, and histograms in Prometheus text format."""
        lines: list[str] = []
        with self._lock:
            for (name, labels), count in sorted(self._counters.items()):
                lines.append(f"# TYPE {name} counter")
                lines.append(f"{name}{self._format_labels(labels)} {count}")
            for (name, labels), val in sorted(self._gauges.items()):
                lines.append(f"# TYPE {name} gauge")
                lines.append(f"{name}{self._format_labels(labels)} {val}")
            for (name, labels), bucket in sorted(self._histograms.items()):
                lbl = self._format_labels(labels)
                lines.append(f"# TYPE {name} summary")
                lines.append(f"{name}_count{lbl} {bucket.count}")
                lines.append(f"{name}_sum{lbl} {bucket.total:.4f}")
        return "\n".join(lines) + ("\n" if lines else "")

    def summary(self) -> dict[str, Any]:
        """Return structured metrics snapshot for the Admin Console and health checks."""
        with self._lock:
            counters = {
                f"{name}{self._format_labels(labels)}": count
                for (name, labels), count in self._counters.items()
            }
            gauges = {
                f"{name}{self._format_labels(labels)}": val
                for (name, labels), val in self._gauges.items()
            }
            histograms: dict[str, dict[str, float]] = {}
            for (name, labels), bucket in self._histograms.items():
                sorted_vals = sorted(bucket.values)
                p95 = (
                    sorted_vals[int(0.95 * (len(sorted_vals) - 1))]
                    if sorted_vals
                    else 0.0
                )
                histograms[f"{name}{self._format_labels(labels)}"] = {
                    "count": bucket.count,
                    "mean": (bucket.total / bucket.count) if bucket.count else 0.0,
                    "p95": p95,
                    "max": bucket.max_val if bucket.count else 0.0,
                }
        return {"counters": counters, "gauges": gauges, "histograms": histograms}


class TraceRecorder:
    """Records per-node pipeline spans into both OpenTelemetry and a bounded trace buffer."""

    def __init__(
        self,
        *,
        metrics: MetricsRegistry | None = None,
        max_traces: int = 500,
        service_name: str = "anchor-engine",
    ) -> None:
        self.metrics = metrics or MetricsRegistry()
        self._max_traces = max_traces
        self._lock = Lock()
        self._traces: OrderedDict[str, QueryTrace] = OrderedDict()
        self._tracer = get_tracer(service_name)

    def start_trace(
        self,
        trace_id: str,
        *,
        tenant_id: str = "default",
        collection_id: str = "default",
        query: str = "",
        lane: Lane = "simple",
        index_generation: str = "",
    ) -> QueryTrace:
        with self._lock:
            existing = self._traces.get(trace_id)
            if existing is not None:
                return existing
            trace = QueryTrace(
                trace_id=trace_id,
                tenant_id=tenant_id,
                collection_id=collection_id,
                query=query,
                lane=lane,
                index_generation=index_generation,
            )
            self._traces[trace_id] = trace
            while len(self._traces) > self._max_traces:
                self._traces.popitem(last=False)
            return trace

    def update_trace_meta(
        self,
        trace_id: str,
        *,
        lane: Lane | None = None,
        index_generation: str | None = None,
    ) -> None:
        with self._lock:
            trace = self._traces.get(trace_id)
            if trace is None:
                return
            if lane is not None:
                trace.lane = lane
            if index_generation is not None:
                trace.index_generation = index_generation

    def record_step(self, trace_id: str, step: TraceStep) -> None:
        with self._lock:
            trace = self._traces.get(trace_id)
            if trace is None:
                trace = QueryTrace(trace_id=trace_id)
                self._traces[trace_id] = trace
                while len(self._traces) > self._max_traces:
                    self._traces.popitem(last=False)
            trace.steps.append(step)

    def get_trace(self, trace_id: str) -> QueryTrace | None:
        with self._lock:
            return self._traces.get(trace_id)

    def list_traces(self, *, tenant_id: str | None = None, limit: int = 50) -> list[QueryTrace]:
        with self._lock:
            items = list(reversed(self._traces.values()))
        if tenant_id is not None:
            items = [t for t in items if t.tenant_id == tenant_id]
        return items[:limit]

    @contextmanager
    def span(
        self, trace_id: str, node: str, detail: dict[str, Any] | None = None
    ) -> Iterator[dict[str, Any]]:
        """Time a pipeline node, emit an OTel span, and record a TraceStep."""
        span_detail: dict[str, Any] = dict(detail or {})
        start = time.perf_counter()
        status = "ok"
        with self._tracer.start_as_current_span(f"anchor.{node}") as otel_span:
            otel_span.set_attribute("anchor.trace_id", trace_id)
            otel_span.set_attribute("anchor.node", node)
            try:
                yield span_detail
            except Exception as exc:
                status = "error"
                span_detail["error"] = type(exc).__name__
                otel_span.set_attribute("error", True)
                raise
            finally:
                duration_ms = round((time.perf_counter() - start) * 1000.0, 3)
                otel_span.set_attribute("anchor.duration_ms", duration_ms)
                self.record_step(
                    trace_id,
                    TraceStep(
                        node=node,
                        status=status,
                        duration_ms=duration_ms,
                        detail=span_detail,
                    ),
                )
                self.metrics.observe_histogram(
                    "anchor_node_latency_ms", duration_ms, {"node": node, "status": status}
                )
