# Current Priorities

*Written 2026-12-11, after the freeze ended; status section added 2026-12-25. Validated by running `serveasy deploy`, `serveasy serve` and a prediction end to end from an installed wheel (no LLM needed).*

Goal: make the product usable. Usable means (1) a new user can run `serveasy deploy model.pkl` and get a prediction, (2) the server's errors are honest (`400`/`403`/`404`, not `500`), and (3) nothing runs untrusted code or leaks another tenant's data.

Every item below is listed with its current behaviour in `docs/reference/known-issues.md`.

## Status, 2026-12-25 (branch `moonshot`, local commits only)

The P0 and most of the P1 items below were fixed overnight on `moonshot`. Each fix has a regression test and the matching `website/verify.py` claim now asserts the new behaviour. Nothing was pushed or published.

Done:

* Numeric auto-versioning; `MODELS_DIR` read by server and CLI; reload re-reads `definition.py` from disk; a model deployed after startup is found on its first request; the arq worker refreshes a changed definition before each job.
* Routing rules live in `<models dir>/routes.json` (override with `ROUTING_FILE`), not in package source; the server re-reads the file when it changes. `canary_percent` is exact. `--routing canary` splits against the previously routed version; `--routing ab` is 50/50; with no earlier version it falls back to static and says so.
* HTTP: missing scope `403`, unknown or foreign job `404`, unroutable model or validator rejection `400`. Async endpoints apply routing. Jobs record `tenant_id` (additive migration; history kept) and are private to their tenant (admin can read all). Rate limits on `/predict/batch`, `/predict/async`, `/predict/async/batch`.
* CLI: deterministic code generation (templates for sklearn, XGBoost, LightGBM, CatBoost, ONNX, sentence-transformers); the LLM is opt-in with `--ai`; no template and no `--ai` writes a scaffold. `--yes` without `--sample-input` infers one when it can. Declined deserialization never loads the artifact. Files with an unrecognised extension are gated like pickles. Validation runs in a separate process. The success message no longer crashes on Windows consoles.
* Synchronous predictions run off the event loop; executors no longer need a `device` attribute; tracing is skipped when only the OpenTelemetry API (no SDK) is installed.
* Packaging: the top-level package is now `serveasy`; `serveasy serve` added; runtime state is relative to the working directory; `.gitignore` rules `models/` and `logs/` had been hiding `serveasy/domain/models` and `serveasy/infra/logs` from the wheel. The wheel was built and exercised from a clean virtualenv (deploy, serve, predict, live canary).
* `serveasy.embed.mount_models(app, ...)` for embedding in an existing FastAPI app.

Done in the second pass (same branch, same day):

* Static pickle analysis (`pickle_scan.py`) and component facts (`components.py`); known-library pickles load without a prompt, unknown ones ask, dangerous ones are refused unless `--allow-dangerous`.
* Templates for TorchScript, Hugging Face folders and sentence-transformers folders.
* `--device` saved in `metadata.json` and honoured by the server; `fix` finds the model class by shape; `TritonExecutor` uses its URL; a timeout returns `504`; async jobs are in metrics and traces; `job_queue_depth` and `jobs_by_status` are read from the store; `POST /admin/reload`; `GET /models/{name}/{version}/metadata`; the `_bytes` envelope.
* New commands: `init` (and `deploy.yaml`), `package`, `export`, `snippets`, `benchmark`, `recommend`, `expose`; `deploy --explain --target --mode`; `fix --dry-run`; target adapters (local, docker, modal, replicate, bentoml, ray, sagemaker); exposure providers (ngrok, cloudflared).
* Inspection and LLM-generation caches keyed by artifact hash.
* Prometheus alert rules; Loki and Alloy in the observability profile.
* Tests reorganised into `tests/cli`, `tests/server`, `tests/ops`, `tests/integration`; shared `FIXTURE` and `ROOT` in `conftest.py`; a real-process end-to-end test (deploy, reload, predict); Redis and Postgres tests that run only with `TEST_REDIS_URL` and `TEST_DATABASE_URL`; `.github/workflows/integration.yml` (a file only; nothing was pushed).
* README repositioned for developers; docs site rebuilt with 153 verified claims.

Not done, and why:

* Not run: Docker (deployment is handled last, by the owner; Dockerfile, Compose, Loki and Alloy files were edited as text), Postgres, Redis, the arq worker against a real Redis, ngrok, cloudflared, Modal, Replicate, a live Groq call. The LLM paths (`--ai`, `fix`) and the platform adapters are tested with mocks only.
* `tests/cli/test_workflow_commands.py` was blocked once by the auto-mode safety check, then run at the end: 2 failures (a mocked `subprocess.run` default argument captured at import, which let the Docker test call the real `docker` binary and fail to connect; and a console-wrapped assertion) were fixed, and all 56 pass.
* The one live test, `test_generate_live_sklearn`, failed against Groq with `NotFound`; it was run once by accident with the owner's key during the overnight work. The default model `llama-3.3-70b-versatile` has probably been retired; confirm and change it (`SERVEASY_LLM_MODEL`) before relying on `--ai`. The test suite no longer reads `.env`.
* Not published to PyPI (no credentials, by design). The Start page still says `git clone`; switch it to `pip install serveasy` only after publishing.

## Remaining

Nothing from the planner is outstanding. Open items are the verifications listed above (real services and a real LLM), which need infrastructure and keys, not code.

## P3: tests and structure

Done on `moonshot` (see the status section): #96, #95, #97, #98. Original note: do #97 (integration and E2E) early. The overnight work added integration-style tests (`tests/test_http_behaviour.py`, `tests/test_cli_deterministic_deploy.py`, `tests/test_packaging.py`) but there is still no test that runs the real server and worker against Redis and Postgres.

## New features

Everything from v1.1 onward stays in the backlog until P0 and P1 are done. One exception worth pulling forward: #31 `POST /admin/reload`, which addresses the reload problem directly.

## Open decision: is the LLM needed in the CLI?

Status: direction chosen 2026-12-15 (see Decisions log at the end). Deterministic templates and `--ai` opt-in are done (2026-12-25). Static pickle analysis and component facts are still open.

Where it is used (all in the CLI; the server never calls an LLM):

1. `interpreter.py`, only when the spec is not "ready" (format, framework and load method all known means it is skipped).
2. `agent.py generate()`, on every deploy.
3. `agent.py fix()`, on each failed validation attempt.
4. The `serveasy fix` command.

Observations from the code:

* The system prompt already carries per-framework hints (PyTorch, XGBoost, LightGBM, CatBoost, ONNX, Transformers) that spell out nearly the code to write.
* `pickle_extractor.py` inspects by running `joblib.load` and imports each framework to `isinstance`-check, so detection depends on which libraries are installed on the machine running the CLI.
* The extractor already records `n_features_in`, `classes`, `pipeline_steps`, `has_predict`, `has_predict_proba`, `objective`, and ONNX inputs and outputs.

Proposal under consideration:

* Static analysis with `pickletools` (module and class names from `GLOBAL`/`STACK_GLOBAL`, no execution) plus an allow-list unpickler to recover state (`classes_`, `feature_names_in_`, ...).
* Deterministic templates for sklearn, XGBoost, LightGBM, CatBoost and ONNX.
* LLM kept as an opt-in fallback (`--ai`) for unknown artifacts and for `fix`.

Not solvable by either approach: a `state_dict` file (no architecture), a pickle of a user-defined class whose source is unavailable, preprocessing that is not in the artifact.

Unmeasured: how often the generated code is right today, and what share of real artifacts templates would cover. A prototype compared against the existing generated files under `models/` would answer both.

Possible bug to check: `torch_extractor.py` calls `torch.load(..., weights_only=True)`, which should reject full-model pickles, which would make its `full_model` branch unreachable. Not run.

## Component detection (planned together with the LLM question)

Source: design chat of 2026-04 (see Decisions log). The inspector should report component facts, not just model facts, and never interpret them:

* Found in the artifact: sklearn `Pipeline` / `ColumnTransformer` / scalers / encoders, torchvision transforms (`Resize`, `Normalize`), Hugging Face tokenizers and processors.
* Preprocessing then resolves in three levels: **embedded** in the artifact (preferred, nothing to configure), **built-in** (a small library), **custom** (user file). A tabular model with no preprocessing found should produce a warning, since predictions may be wrong without it.
* The interpreter chooses components; it does not write preprocessing code. The runtime executes a declarative pipeline spec.

State today: for sklearn the extractor records `pipeline_steps` only; `serveasy/domain/processing` has base classes and an identity processor; there is no component extraction. The framework (embedded + custom) belongs in v1; a large built-in library does not.

This is the same direction as the LLM proposal above (deterministic facts and templates first), so they should be one design.

## Distribution goal: `pip install serveasy`

Goal set 2026-12-15. Findings from checking the current state (2026-12-15):

* PyPI: `https://pypi.org/pypi/serveasy/json` returned 404, so the name looked unclaimed when checked. A name is only reserved by publishing. `se` is already taken on PyPI; that matters only for a package named `se` (our `se` command is a console-script alias), but if both were installed the two scripts would collide.
* (Done 2026-12-25: the package is now `serveasy`.) The wheel shipped a top-level package named `app` (`[tool.hatch.build.targets.wheel] packages = ["app"]`). Installing that into site-packages would clash with any other `app` package. It needs to become `serveasy` before publishing. Size of that change: 82 Python files, 891 import lines, plus string references (`Dockerfile` uvicorn target, `docker-compose.yml` worker command, `pyproject.toml` script entries, test patch targets).
* Models are read from `./models` relative to the working directory, and `MODELS_DIR` is not read (known issue). That works for a pip install used from a project folder, but the Docker/`MODELS_DIR` mismatch should be fixed first.
* The public Start page keeps `git clone` until the package is published. The wheel installs and runs from a clean virtualenv (2026-12-25), so what remains is publishing it (name check, TestPyPI first).

## Decisions log

| Date | Decision |
|---|---|
| 2026-12-15 | Component detection and the LLM-reduction work are planned as one design, after Step 0. |
| 2026-12-15 | Embedded FastAPI integration (`mount_model(app, ...)` or a generated router, no extra port) added to the backlog; not scheduled until P0 is done. |
| 2026-12-15 | Distribution goal is a pip-installable package (`pip install serveasy`). |
| 2026-12-25 | Overnight work on `moonshot`, owner asleep: breaking changes accepted where the docs called for them (package rename, error codes); deterministic-first deploy with LLM opt-in; routing moved to a data file. Local commits only; nothing pushed, published or merged. |
| 2026-12-15 | Public demo endpoint: no decision (left open). |
| 2026-12-15 | Generalising to an artifact-to-runtime engine (Python functions, MCP tools): no decision (left open). Reference: design chats of 2026-11. |

## Open questions

* Job-system scope: should the retries, budgets, cancellation and cleanup code be fix-only (correctness bugs, no new features)? Raised by the design chat of 2025-12, which called work after job persistence a job-orchestration platform rather than inference. Undecided.
* Release gate: deploy and predict for `.pkl`, `.onnx` and `.pt` from a clean checkout, then a versioned release with changelog and known limitations. Not yet adopted.
