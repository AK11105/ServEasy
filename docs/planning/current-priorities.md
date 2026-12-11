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

Status: not decided.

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
