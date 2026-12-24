# Known Issues

Defects in the current code, each checked against the running code by the docs build (`website/verify.py`). Fix order is in `docs/planning/current-priorities.md`. Fixed on the `moonshot` branch (2026-12): tenant-scoped jobs, 403/404/400 status codes, async routing, rate limits on batch and async routes, live reload, `MODELS_DIR`, routes file, exact canary percent, numeric versions, the pickle gate for unrecognised extensions, validation in a separate process, `--yes` without `--sample-input`, and deterministic code generation (LLM only with `--ai`). When one is fixed, update the matching claim in `website/verify.py` and the Help page, then remove it here.

## Security

| Issue | Impact | Workaround |
|---|---|---|

## Execution and models

| Issue | Actual behaviour |
|---|---|
| Synchronous predictions block the server's event loop while they run | Requests are effectively serialised within one process |
| `OnnxExecutor`, `TritonExecutor` and custom executors without a `device` attribute | Synchronous requests routed to them fail with `500` |
| `TritonExecutor` ignores its `url` | It runs the pipeline in a local thread pool and sends nothing to Triton |

## CLI

| Issue | Actual behaviour |
|---|---|
| `--device` | Shown in the preview but not saved; execution is set in `app/config/execution.py` |
| `--dry-run` help text | Says validation runs; the command actually stops after the preview |
| `fix` on a hand-written definition | Requires the generated class name `_GeneratedModel` |

## Observability

| Issue | Actual behaviour |
|---|---|
| Async jobs | Not counted in request, error or latency metrics, and not traced |
| `job_queue_depth` with Redis | Incremented by the API and decremented in the worker, so the scraped value only grows |
| `job_queue_depth` after a model lookup failure | Not decremented |
| OpenTelemetry API installed without the SDK | Server startup fails with an import error |
