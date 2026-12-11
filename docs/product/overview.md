# Product Overview

*Maintainer's view, 2026-12-11. The public pages (`website/content/pages/`) say the same things for users; every statement there is verified against the code by `website/verify.py`. Positioning and persona reasoning is in `strategy.md`.*

## What it is

ServEasy takes a trained model and turns it into an HTTP service. A user points the CLI at a model file (or writes a small Python class by hand), and the server then offers prediction endpoints with auth, version routing, background jobs and monitoring.

Primary user (from `strategy.md`): an ML developer (student, researcher, freelancer, hackathon team) who has a model and wants someone to hit it over HTTP. Not enterprise MLOps.

## The user journey, and what exists at each step

| Step | User action | What exists today |
|---|---|---|
| 1. Get a server | Install and start | FastAPI service; dev API keys; Docker Compose stack. |
| 2. Get a model in | `serveasy deploy model.pkl`, or hand-write `models/<name>/<version>/definition.py` | CLI inspects the file, an LLM writes `load()`/`predict()`, the CLI validates it, writes files. |
| 3. Try it | Open `/playground`, `/docs`, or `curl /predict` | Browser playground, OpenAPI, sync/batch/async endpoints. |
| 4. Share it | LAN or tunnel | The roadmap lists LAN exposure under v1.0; not checked in this review. Tunnels (`expose`) are backlog. |
| 5. Roll out versions | Routing rules | static, canary, A/B. |
| 6. Run it for real | Compose, Postgres, Redis, keys | Documented, with config checked by the docs build. The live Postgres, Redis and worker stack has not been run in this review. Several behaviours differ at scale (see the Production page). |
| 7. Watch it | Metrics, logs, traces | Prometheus, Grafana dashboard, `serveasy logs`, optional OpenTelemetry. |

## Product surfaces

* **Server** (`app/`): endpoints, registry, pipeline, executors, jobs, auth, metrics.
* **CLI** (`serveasy`, alias `se`): `deploy`, `fix`, `logs`. Separate from the server; this is the only part that calls an LLM.
* **Playground**: browser UI served by the server.
* **Public docs**: `website/`, built and published by `.github/workflows/docs.yml`.

## Where the product is strong, and where it is not (honest status)

Strong, and covered by checks: the request path (sync, batch, async, jobs), API-key auth and scopes, routing strategies, rate limiting on `/predict` and `/models`, metrics and logs.

Weak, from `docs/reference/known-issues.md`: first-run reliability of `deploy` (depends on an LLM service; unverified end to end since the freeze), version and model-reload handling, HTTP error codes (several `500`s that should be `4xx`), and the security items around untrusted artifacts. Order of work: `docs/planning/current-priorities.md`.

## Getting hands-on with the product (not the code)

Do these as a user would, with the public guides open. Each exercise names the thing to notice.

1. **Start page.** Install, start the server, ask for a prediction with the dev key. Notice: how many steps before the first answer.
2. **Serve your own model.** Deploy a small sklearn pickle with the CLI. Notice: every prompt, how long it takes, what is written under `models/`.
3. **Break it on purpose.** Call `/predict` with no key, a wrong scope, a bad input, an unknown model. Notice: which responses are `500`.
4. **Routing.** Create two versions and try canary and A/B. Notice: the canary percentage is off by one (known issue).
5. **Async.** Submit a job, poll it, restart the worker mid-job. Notice: stuck jobs.
6. **Observe.** Open Grafana and `serveasy logs`. Notice: async jobs missing from the dashboards.
7. **Production page.** Follow it literally on a clean machine. Notice: anything the checklist assumes.

Write down every point of friction; those notes are the product backlog's best input.
