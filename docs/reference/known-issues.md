# Known Issues

Defects in the current code, each checked against the running code by the docs build (`website/verify.py`). Fix order is in `docs/planning/current-priorities.md`. When one is fixed, update the matching claim in `website/verify.py` and the Help page, then remove it here.

## Security

| Issue | Impact | Workaround |
|---|---|---|
| The CLI pickle gate does not cover every pickle file. An artifact whose format is detected as `unknown` can be deserialized without `--allow-load`. | Running `deploy` on an untrusted file can execute code. | Only run the CLI on artifacts you trust. |
| `deploy` validation loads the artifact and runs the generated code in the CLI process, even if you declined deserialization. | Same as above. | Same as above. |
| Job lookups are not restricted by tenant. | A valid key can read another tenant's job if it knows the job ID. | Treat job IDs as sensitive. |
| Only `/predict` and `/models` are rate limited. | Batch and async endpoints have no limit. | Rate limit at your reverse proxy. |

## API

| Issue | Actual behaviour |
|---|---|
| Missing scope on `/predict*` and `/models` | `500` instead of `403` |
| Unknown job ID on `GET /jobs/{job_id}` | `500` instead of `404` |
| `version` omitted on async endpoints | `500`; routing is not applied |
| `version` omitted for a model with no routing rule | `500` instead of `400` |
| Validator rejects an input | `500` instead of `400` |

## Execution and models

| Issue | Actual behaviour |
|---|---|
| Synchronous predictions block the server's event loop while they run | Requests are effectively serialised within one process |
| `OnnxExecutor`, `TritonExecutor` and custom executors without a `device` attribute | Synchronous requests routed to them fail with `500` |
| `TritonExecutor` ignores its `url` | It runs the pipeline in a local thread pool and sends nothing to Triton |
| Hot reload reuses the already imported `definition.py` | Code edits need a server restart |
| The arq worker has no reload mechanism | Restart the worker after deploying a model |
| `canary_percent: N` | The canary receives `N - 1` percent |
| The container image sets `MODELS_DIR` | The code does not read it; models are read from `./models` |

## CLI

| Issue | Actual behaviour |
|---|---|
| `--device` | Shown in the preview but not saved; execution is set in `app/config/execution.py` |
| `--routing canary` | Primary and canary are both the new version |
| Auto-versioning once `v10` exists | Versions are sorted as text, so `v10` is proposed again and would overwrite it |
| `--yes` without `--sample-input` | Fails unless the interpretation stage supplies a sample |
| `--dry-run` help text | Says validation runs; the command actually stops after the preview |
| `fix` on a hand-written definition | Requires the generated class name `_GeneratedModel` |

## Observability

| Issue | Actual behaviour |
|---|---|
| Async jobs | Not counted in request, error or latency metrics, and not traced |
| `job_queue_depth` with Redis | Incremented by the API and decremented in the worker, so the scraped value only grows |
| `job_queue_depth` after a model lookup failure | Not decremented |
| OpenTelemetry API installed without the SDK | Server startup fails with an import error |
