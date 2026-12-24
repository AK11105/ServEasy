# Current Priorities

*Written 2026-12-11, after the freeze ended. This is an assessment from reading the code and from the checks in `website/verify.py`. It has not yet been validated by running `serveasy deploy` end to end (that needs a Groq key).*

Goal: make the product usable. Usable means (1) a new user can run `serveasy deploy model.pkl` and get a prediction, (2) the server's errors are honest (`400`/`403`/`404`, not `500`), and (3) nothing runs untrusted code or leaks another tenant's data.

Every item below is listed with its current behaviour in `docs/reference/known-issues.md`.

## Step 0: prove the happy path

* One live test, `test_generate_live_sklearn`, failed with a `NotFound` error from Groq. Cause unconfirmed. If the default model `llama-3.3-70b-versatile` is retired, `deploy` fails for everyone.
* With a key set, run deploy, serve, predict on a real `.pkl`. Record the result here.

## P0: users hit these first

| Issue | Why it blocks |
|---|---|
| Auto-versioning compares versions as text; once `v10` exists, `v10` is proposed again and overwritten | Silent data loss |
| `MODELS_DIR` is set in the image but never read | Deployed models may not appear in the container |
| Hot reload reuses the imported `definition.py`; the arq worker has no reload | A deployed or fixed model keeps serving old code |
| `--routing canary` makes primary and canary the same version; `canary_percent: N` gives the canary `N-1` percent | Routing does the wrong thing |
| `--yes` without `--sample-input` fails | CI mode is unreliable |

## P0 beyond a laptop (security)

* Pickle gate bypass for `unknown`-format files.
* `deploy` validation runs generated code in the CLI process even if deserialization was declined.
* Job lookups are not tenant-scoped.
* Batch and async endpoints are not rate limited.

## P1: wrong behaviour

* Missing scope, unknown job, omitted version and validator rejection all return `500` (should be `403`, `404`, `400`). Probably one shared exception-handling fix.
* Synchronous predictions block the event loop.
* `OnnxExecutor`, `TritonExecutor` and custom executors without `device` fail with `500`; `TritonExecutor` ignores its `url`.
* `--device` is not saved; `fix` requires the generated class name `_GeneratedModel`.

## P2: observability

Async jobs are absent from metrics and traces; `job_queue_depth` only grows with Redis; OpenTelemetry API without the SDK crashes startup.

## P3: tests and structure

Planner items #96, #95, #97, #98 (in that order). Do #97 (integration and E2E) early: it would have caught most of P0.

## New features

Everything from v1.1 onward stays in the backlog until P0 and P1 are done. One exception worth pulling forward: #31 `POST /admin/reload`, which addresses the reload problem directly.

## Open decision: is the LLM needed in the CLI?

Status: direction chosen 2026-12-15 (see Decisions log at the end); exact scope not final. Plan it together with component detection, after Step 0.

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
* The wheel ships a top-level package named `app` (`[tool.hatch.build.targets.wheel] packages = ["app"]`). Installing that into site-packages would clash with any other `app` package. It needs to become `serveasy` before publishing. Size of that change: 82 Python files, 891 import lines, plus string references (`Dockerfile` uvicorn target, `docker-compose.yml` worker command, `pyproject.toml` script entries, test patch targets).
* Models are read from `./models` relative to the working directory, and `MODELS_DIR` is not read (known issue). That works for a pip install used from a project folder, but the Docker/`MODELS_DIR` mismatch should be fixed first.
* The public Start page keeps `git clone` until `pip install` actually works. Do not document it earlier.

## Decisions log

| Date | Decision |
|---|---|
| 2026-12-15 | Component detection and the LLM-reduction work are planned as one design, after Step 0. |
| 2026-12-15 | Embedded FastAPI integration (`mount_model(app, ...)` or a generated router, no extra port) added to the backlog; not scheduled until P0 is done. |
| 2026-12-15 | Distribution goal is a pip-installable package (`pip install serveasy`). |
| 2026-12-15 | Public demo endpoint: no decision (left open). |
| 2026-12-15 | Generalising to an artifact-to-runtime engine (Python functions, MCP tools): no decision (left open). Reference: design chats of 2026-11. |

## Open questions

* Job-system scope: should the retries, budgets, cancellation and cleanup code be fix-only (correctness bugs, no new features)? Raised by the design chat of 2025-12, which called work after job persistence a job-orchestration platform rather than inference. Undecided.
* Release gate: deploy and predict for `.pkl`, `.onnx` and `.pt` from a clean checkout, then a versioned release with changelog and known limitations. Not yet adopted.
