"""Unit tests for Anchor OpenTelemetry tracing and Prometheus metrics."""

from __future__ import annotations

import pytest

from anchor.core.telemetry import MetricsRegistry, TraceRecorder


@pytest.mark.unit
def test_trace_recorder_captures_spans_and_exports_prometheus_metrics() -> None:
    metrics = MetricsRegistry()
    recorder = TraceRecorder(metrics=metrics)

    with recorder.span("tr-123", "retrieve", {"lane": "simple"}):
        pass

    trace = recorder.get_trace("tr-123")
    assert trace is not None
    assert len(trace.steps) == 1
    assert trace.steps[0].node == "retrieve"
    assert trace.steps[0].detail["lane"] == "simple"

    metrics.inc_counter("anchor_queries_total", {"lane": "simple"})
    metrics.observe_histogram("anchor_query_latency_ms", 42.5, {"lane": "simple"})
    prom_text = metrics.render_prometheus()
    assert 'anchor_queries_total{lane="simple"} 1' in prom_text
    assert 'anchor_query_latency_ms_count{lane="simple"} 1' in prom_text
