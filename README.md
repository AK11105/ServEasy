# ServEasy

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.136+-green.svg)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Serve a trained model over HTTP from one command, then deploy it anywhere.

```bash
serveasy deploy ./sentiment.pkl     # inspect, write the serving code, validate, register
serveasy serve                      # POST /predict
```

The command is `serveasy`, with `se` as a short alias. Documentation: https://ak11105.github.io/ServEasy/

> Read [Known Issues](https://ak11105.github.io/ServEasy/help.html#known-issues) before relying on it in production.

---

## What you get

- **A deploy command that does not need an LLM.** `serveasy deploy` reads a scikit-learn, XGBoost, LightGBM, CatBoost, ONNX, sentence-transformers, TorchScript or Hugging Face model, writes `load()` and `predict()` from a built-in template, runs it once in a separate process to prove it works, and records what it did in `metadata.json`. `--ai` adds an LLM for frameworks without a template.
- **Pickle safety that you can see.** Before anything is loaded, the file's imports are read without running them. Known ML libraries load, your own code asks first, system calls are refused. `--explain` tells you what it decided and why.
- **One config file.** `serveasy init` writes a `deploy.yaml`; after that `serveasy deploy` is the whole command.
- **A server you can embed or run.** Sync, batch and async prediction, canary and A/B routing, API keys with scopes, rate limits, a browser playground, and `serveasy.embed.mount_models(app)` to serve models from inside your own FastAPI app.
- **Ways out.** `serveasy package` builds a pinned, checksummed bundle; `export` writes Docker, Modal, Replicate, BentoML, Ray or SageMaker files; `deploy --target` and `expose` do it for you, only after a confirmation.
- **Client code and numbers.** `serveasy snippets` prints curl, Python and JavaScript; `serveasy benchmark` measures p50, p95, p99 and throughput; `serveasy recommend` scores readiness and ranks targets.
- **Observability included.** Prometheus metrics (sync, async and worker), alert rules, structured JSON logs, optional OpenTelemetry traces, and an optional Loki and Grafana stack.
- **No infrastructure to start.** SQLite and an in-process queue; Postgres and Redis only when you want them.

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
uv sync --extra cli --extra frameworks     # or: pip install -e ".[cli,frameworks]"

uv run serveasy deploy ./sentiment.pkl     # asks a few questions, or pass --yes with flags
uv run serveasy serve

curl -X POST http://localhost:8000/predict \
  -H "X-API-Key: dev-key" -H "Content-Type: application/json" \
  -d '{"model": "sentiment", "version": "v1", "data": "this movie was great"}'
```

No Docker required. The development keys (`dev-key`, `admin-key`) are public: set `API_KEYS` before exposing the server. The deploy step loads and runs your artifact, so only use files you trust.

Repeat deploys from a file, and try the rest:

```bash
serveasy init ./sentiment.pkl          # writes deploy.yaml
serveasy deploy                        # reads it
serveasy deploy ./m.pkl --explain --dry-run
serveasy snippets sentiment
serveasy benchmark sentiment -n 200
serveasy package sentiment             # dist/sentiment-v1/ and a zip
serveasy export sentiment --target docker
serveasy recommend sentiment
```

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
| [CLI](https://ak11105.github.io/ServEasy/cli.html) | deploy, init, package, export, snippets, benchmark, recommend, expose, fix, logs |
| [How it works](https://ak11105.github.io/ServEasy/how-it-works.html) | Architecture, with diagrams |
| [Configuration](https://ak11105.github.io/ServEasy/config.html) | Environment variables, keys, executors |
| [Production](https://ak11105.github.io/ServEasy/production.html) | Docker stack and launch checklist |
| [Help and known issues](https://ak11105.github.io/ServEasy/help.html) | Error lookup and the full bug list |

---

## License

[MIT](LICENSE)
