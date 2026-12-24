# ServEasy

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.136+-green.svg)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Task-agnostic ML inference backend. Serve a trained model (PyTorch, sklearn, ONNX or other Python code) over HTTP without changing the engine's core.

The command is `serveasy`, with `se` as a short alias. Documentation: https://ak11105.github.io/ServEasy/

---

> Read [Known Issues](https://ak11105.github.io/ServEasy/help.html#known-issues) before using it.


## Why ServEasy?

Deploying a trained model means writing the same glue code every time: HTTP routing, job tracking, auth, rate limiting, async queues, observability. ServEasy handles that so you only write the model logic.

Plug in a trained artifact. The engine handles the rest.

---

## Key Features

- **HTTP inference serving** — sync, batch, and async endpoints out of the box
- **Inference Playground** — built-in web UI at `/playground` for testing predictions in-browser
- **Deployment CLI** — `serveasy deploy` turns a scikit-learn, XGBoost, LightGBM, CatBoost, ONNX or sentence-transformers file into a served model from built-in templates (no LLM needed; `--ai` adds one for other frameworks)
- **Embeddable** — `serveasy.embed.mount_models(app)` serves models from inside your own FastAPI app
- **Model versioning + routing** — static, canary and A/B strategies
- **Async job queue** — arq + Redis, or in-process when Redis is not configured
- **Execution policy** — per-model thread pools and timeouts
- **Authentication + scopes** — API keys, with per-tenant rate limits on `/predict` and `/models`
- **Observability** — Prometheus metrics, structured JSON logs, optional OpenTelemetry tracing
- **No-dependency quickstart** — SQLite and in-process jobs, no Docker required

---

## Architecture

```
HTTP adapter → services → domain
                  │
                  ├── execution (thread pools, chosen by ExecutionPolicy)
                  └── infra (SQLite / Postgres job store, arq queue)
```

---

## Quickstart

```bash
git clone https://github.com/AK11105/ServEasy.git
cd ServEasy
uv sync          # or: pip install -e .

uv run serveasy serve

curl -X POST http://localhost:8000/predict \
  -H "X-API-Key: dev-key" \
  -H "Content-Type: application/json" \
  -d '{"model": "echo", "version": "v1", "data": "hello"}'
# → {"result": "hello"}
```

No Docker required. SQLite and an in-process thread pool handle everything locally.

---

## Deploy a Model in One Command

```bash
uv sync --extra cli --extra frameworks

uv run serveasy deploy ./sentiment.pkl
uv run serveasy serve
```

The CLI inspects the artifact, writes `load()` and `predict()` from a built-in template, validates the pipeline in a separate process and writes the definition file and a routing rule. A running server picks the model up on its first request. It loads and runs the artifact, so only use files you trust. For frameworks without a template (PyTorch, Transformers), pass `--ai` with `GROQ_API_KEY` set, or complete the scaffold by hand.

Non-interactive (CI):

```bash
serveasy deploy ./sentiment.pkl \
  --name sentiment --version v1 \
  --device cpu --routing static \
  --sample-input "this movie was great" \
  --yes
```

---

## Full Stack for Development (Postgres + Redis)

```bash
cp .env.example .env
bash dev.sh
```

Builds the image and starts Postgres, Redis, the API server and the arq worker with Docker Compose. Change the sample keys and passwords in `.env` before exposing it. See [Production](https://ak11105.github.io/ServEasy/production.html).

---

## Documentation

| | |
|---|---|
| [Get started](https://ak11105.github.io/ServEasy/start.html) | Install, run, first request |
| [Serve a model](https://ak11105.github.io/ServEasy/serve-a-model.html) | With the CLI or by hand |
| [API](https://ak11105.github.io/ServEasy/api.html) | Every endpoint and status code |
| [CLI](https://ak11105.github.io/ServEasy/cli.html) | deploy, fix, logs |
| [How it works](https://ak11105.github.io/ServEasy/how-it-works.html) | Architecture, with diagrams |
| [Configuration](https://ak11105.github.io/ServEasy/config.html) | Environment variables, keys, executors |
| [Production](https://ak11105.github.io/ServEasy/production.html) | Docker stack and launch checklist |
| [Help and known issues](https://ak11105.github.io/ServEasy/help.html) | Error lookup and the full bug list |

---

## License

[MIT](LICENSE)
