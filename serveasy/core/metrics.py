from prometheus_client import Counter, Histogram, Gauge, CollectorRegistry

REGISTRY = CollectorRegistry()

# Request-Level — tenant label added for per-tenant observability

INFERENCE_REQUESTS = Counter(
    "inference_requests_total",
    "Total inference requests",
    ["model", "version", "tenant"],
    registry=REGISTRY,
)

INFERENCE_ERRORS = Counter(
    "inference_errors_total",
    "Total inference errors",
    ["model", "version", "error_type", "tenant"],
    registry=REGISTRY,
)

INFERENCE_LATENCY = Histogram(
    "inference_latency_seconds",
    "Inference latency",
    ["model", "version", "tenant"],
    buckets=(0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10),
    registry=REGISTRY,
)

# Executor Level

EXECUTOR_INFLIGHT = Gauge(
    "executor_inflight",
    "Number of in-flight inference executions",
    ["device"],
    registry=REGISTRY,
)

EXECUTOR_TIMEOUTS = Counter(
    "executor_timeouts_total",
    "Total executor timeouts",
    ["device"],
    registry=REGISTRY,
)

# Async jobs record into the same request/error/latency series as sync calls.

from contextlib import contextmanager
import time as _time


@contextmanager
def observe_inference(model: str, version: str, tenant: str, tracer=None, span_name: str | None = None):
    """Count one inference, time it, and count an error if the body raises (the error is re-raised)."""
    INFERENCE_REQUESTS.labels(model, version, tenant).inc()
    start = _time.time()
    span_cm = tracer.start_as_current_span(span_name or f"inference:{model}:{version}") if tracer else None
    span = span_cm.__enter__() if span_cm else None
    if span is not None:
        span.set_attribute("model", model)
        span.set_attribute("version", version)
        span.set_attribute("tenant_id", tenant)
    try:
        yield
        INFERENCE_LATENCY.labels(model, version, tenant).observe(_time.time() - start)
    except BaseException as exc:
        INFERENCE_ERRORS.labels(model, version, type(exc).__name__, tenant).inc()
        if span is not None:
            span.record_exception(exc)
        raise
    finally:
        if span_cm:
            span_cm.__exit__(None, None, None)


# Job Queue

JOB_QUEUE_DEPTH = Gauge(
    "job_queue_depth",
    "Number of jobs currently in PENDING state (read from the job store at scrape time, "
    "so it is correct with or without Redis and across API/worker processes)",
    ["model", "version"],
    registry=REGISTRY,
)

JOBS_BY_STATUS = Gauge(
    "jobs_by_status",
    "Jobs in the job store by status. Includes async jobs run by the worker.",
    ["model", "version", "status"],
    registry=REGISTRY,
)

_seen_job_labels: set = set()
_seen_status_labels: set = set()


def refresh_job_gauges(counts: dict) -> None:
    """Set the job gauges from {(model, version, status): n}. Labels that disappeared go to 0."""
    depth: dict = {}
    for (model, version, status), n in counts.items():
        JOBS_BY_STATUS.labels(model, version, status).set(n)
        _seen_status_labels.add((model, version, status))
        if str(status).lower() == "pending":
            depth[(model, version)] = depth.get((model, version), 0) + n
    for key in _seen_status_labels - set(counts):
        JOBS_BY_STATUS.labels(*key).set(0)
    for key, n in depth.items():
        JOB_QUEUE_DEPTH.labels(*key).set(n)
        _seen_job_labels.add(key)
    for key in _seen_job_labels - set(depth):
        JOB_QUEUE_DEPTH.labels(*key).set(0)
