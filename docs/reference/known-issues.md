# Known Issues

Defects in the current code, each checked against the running code by the docs build (`website/verify.py`). Fix order is in `docs/planning/current-priorities.md`. Fixed on the `moonshot` branch (2026-12): tenant-scoped jobs, 403/404/400 status codes, async routing, rate limits on batch and async routes, live reload, `MODELS_DIR`, routes file, exact canary percent, numeric versions, the pickle gate for unrecognised extensions, validation in a separate process, `--yes` without `--sample-input`, and deterministic code generation (LLM only with `--ai`), startup with the OpenTelemetry API but no SDK, synchronous predictions blocking the event loop, executors without a `device` attribute. When one is fixed, update the matching claim in `website/verify.py` and the Help page, then remove it here.

## Security

| Issue | Impact | Workaround |
|---|---|---|

## Execution and models

| Issue | Actual behaviour |
|---|---|
| The `gpu` executor | A smaller thread pool; there is no device placement. Putting a model on a GPU is the model code's job |
| A/B weights not summing to 100 | Some requests fail |
| A timed-out call that is already running | The request gets `504`, but the running call is not stopped. Calls still queued are dropped |

## CLI

| Issue | Actual behaviour |
|---|---|
| `--dry-run` help text | Says validation runs; the command actually stops after the preview |
| Pickle scan | A safeguard, not a sandbox. A file that imports only known ML libraries is loaded without asking; loading still runs those libraries' own code |
| `.pt` full pickled models | Reported, never loaded for inspection; the deploy needs `--ai` or a hand-written definition |

## Observability

| Issue | Actual behaviour |
|---|---|
| Tracing | Single predictions and async jobs only; batch calls have no span |
| Loki, Alloy, alert rules | Written and checked for syntax and metric names; not run against live services |
