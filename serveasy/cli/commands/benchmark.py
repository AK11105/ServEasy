"""serveasy benchmark: how fast is a deployed model?

In-process (default): loads the model the way the server does and times pipeline.run(). That is the
model's own cost, with no HTTP in the way. With --url it times real requests against a running server.
"""
from __future__ import annotations

import json
import statistics
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from rich.console import Console
from rich.table import Table

from serveasy.cli.core.refs import record_of, resolve_ref

console = Console()


def percentile(sorted_values: list[float], p: float) -> float:
    if not sorted_values:
        return 0.0
    k = (len(sorted_values) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (k - lo)


def summarise(latencies_s: list[float], wall_s: float, errors: int = 0) -> dict:
    ms = sorted(x * 1000 for x in latencies_s)
    return {
        "requests": len(ms) + errors, "errors": errors,
        "mean_ms": round(statistics.fmean(ms), 3) if ms else 0.0,
        "p50_ms": round(percentile(ms, 50), 3), "p95_ms": round(percentile(ms, 95), 3),
        "p99_ms": round(percentile(ms, 99), 3), "max_ms": round(ms[-1], 3) if ms else 0.0,
        "throughput_rps": round(len(ms) / wall_s, 2) if wall_s > 0 else 0.0,
    }


def bench_in_process(pipeline, sample, n: int, warmup: int) -> dict:
    for _ in range(warmup):
        pipeline.run(sample)
    lat: list[float] = []
    errors = 0
    start = time.perf_counter()
    for _ in range(n):
        t = time.perf_counter()
        try:
            pipeline.run(sample)
            lat.append(time.perf_counter() - t)
        except Exception:
            errors += 1
    return summarise(lat, time.perf_counter() - start, errors)


def bench_http(url: str, body: dict, api_key: str, n: int, warmup: int, concurrency: int) -> dict:
    payload = json.dumps(body).encode()

    def call() -> float | None:
        req = urllib.request.Request(
            url.rstrip("/") + "/predict", data=payload, method="POST",
            headers={"X-API-Key": api_key, "Content-Type": "application/json"},
        )
        t = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310  (the URL is the user's own server)
                r.read()
            return time.perf_counter() - t
        except Exception:
            return None

    for _ in range(warmup):
        call()
    lat: list[float] = []
    errors = 0
    lock = threading.Lock()
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        for r in pool.map(lambda _: call(), range(n)):
            with lock:
                if r is None:
                    errors += 1
                else:
                    lat.append(r)
    return summarise(lat, time.perf_counter() - start, errors)


def run_benchmark(ref: str, *, n: int = 100, warmup: int = 5, input_json: str | None = None,
                  url: str | None = None, api_key: str = "dev-key", concurrency: int = 1,
                  as_json: bool = False) -> None:
    try:
        name, version = resolve_ref(ref)
    except ValueError as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)
    record = record_of(name, version)
    raw = input_json if input_json is not None else record.get("sample_input")
    if raw is None:
        console.print("[red]Error:[/red] no sample input recorded for this model. Pass --input.")
        sys.exit(1)
    from serveasy.cli.core.sample_input import parse_sample_input
    sample = parse_sample_input(raw)

    if url:
        stats = bench_http(url, {"model": name, "version": version, "data": sample}, api_key, n, warmup, concurrency)
        mode = f"HTTP {url} x{concurrency}"
    else:
        from serveasy.domain.registry.registry import ModelRegistry
        t = time.perf_counter()
        try:
            pipeline = ModelRegistry().get(name, version)
        except Exception as e:
            console.print(f"[red]Error:[/red] could not load {name}:{version}: {e}")
            sys.exit(1)
        stats = bench_in_process(pipeline, sample, n, warmup)
        stats["load_ms"] = round((time.perf_counter() - t) * 1000, 1)
        mode = "in-process"
    stats.update(model=f"{name}:{version}", mode=mode)

    if as_json:
        print(json.dumps(stats))
        return
    table = Table(title=f"{name}:{version} ({mode})", show_header=False, box=None, padding=(0, 2))
    for k in ("requests", "errors", "mean_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms", "throughput_rps", "load_ms"):
        if k in stats:
            table.add_row(k, str(stats[k]))
    console.print(table)
