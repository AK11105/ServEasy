# Issue Planner

> **Status:** Active. Frozen 2026-07-26, resumed 2026-12 (see `history.md`).
>
> Every item below was implemented on the local `moonshot` branch (2026-12-25) and is marked ✅ Done (moonshot). Nothing has been pushed, merged or published. Each has tests; docs claims in `website/verify.py` assert the behaviour.

One branch per issue. Branch naming: `fix/<number>-<short-description>` for bugs, `feat/<number>-<short-description>` for enhancements.

See `docs/planning/roadmap.md` for release scope decisions.

---

## Tier 1 — Bugs (all resolved)

| # | Title | Branch | Status |
|---|-------|--------|--------|
| #14 | Inspector exits non-zero and discards all metadata on any exception | `fix/14-inspector-exception-handling` | ✅ Done |
| #15 | Inspector uses pickle.load for all formats, crashing on ONNX and PyTorch `.pt` | `fix/15-inspector-format-routing` | ✅ Done |
| #21 | `_parse_methods` conflates load() and predict() into one block | `fix/21-parse-methods` | ✅ Done |
| #20 | `_splice_methods` regex corrupts definition.py when class has helper methods | `fix/20-splice-methods` | ✅ Done |
| #23 | Reused temp dir across validation retries causes stale module state | `fix/23-validator-stale-module` | ✅ Done |
| #18 | sample_input passed as raw string to validate_pipeline, breaking numeric models | `fix/18-sample-input-type` | ✅ Done |
| #22 | write_scaffold crashes with KeyError when ArtifactMetadata fields are None | `fix/22-write-scaffold-none-fields` | ✅ Done |
| #19 | fix command exits immediately in CI / non-interactive mode | `fix/19-fix-command-ci-mode` | ✅ Done |
| #3 | Deployed models invisible to Docker containers and `reload()` can't discover post-startup models | `fix/3-models-volume-and-reload-discovery` | ✅ Done |
| #50 | fix: resolve 34 failing tests — lifespan job store init, Redis retry race, Groq key skip guard | `fix/50-failing-tests` | ✅ Done |
| #40 | infra: add memory limit to api service and parameterize DB/Redis credentials | `fix/40-docker-compose-hardening` | ✅ Done |
| #38 | fix(ci): pip-audit auditing system Python instead of project venv | `fix/38-pip-audit-venv` | ✅ Done |

---

## Tier 2 — Enhancements

### v1.0 — Engine (artifact → endpoint) ✅ Complete

*Phase 8 work. Ship condition: `serveasy deploy model.pkl` reliably returns `http://localhost:8000/predict` for pkl/joblib/onnx/pt.*

| # | Title | Branch | Status |
|---|-------|--------|--------|
| #56 | Add FieldValue provenance to ArtifactMetadata interpreted fields | `feat/56-field-provenance` | ✅ Done |
| #57 | Add ExtractorRegistry for plugin-based format discovery | `feat/57-extractor-registry` | ✅ Done |
| #58 | Add DeploymentSpecCandidate builder and _derive_readiness rules | `feat/58-deployment-spec-builder` | ✅ Done |
| #59 | Add pickle safety gate and --allow-load flag | `feat/59-pickle-safety-gate` | ✅ Done |
| #16 | Add LLM interpretation stage between inspection and codegen | `feat/16-llm-interpretation-stage` | ✅ Done |
| #17 | Add --framework flag to deploy to override framework detection | `feat/17-framework-flag` | ✅ Done |
| #24 | Add --yes flag for CI mode | `feat/24-yes-flag` | ✅ Done |
| #25 | Include sample_input in generate(), fix(), and interpretation prompts | `feat/25-sample-input-in-prompts` | ✅ Done |
| #90 | Multi-modal sample input | `feat/90-multimodal-sample-input` | ✅ Done |

### v1.0 — Reliability & Persistent Logging ✅ Complete

| # | Title | Branch | Status |
|---|-------|--------|--------|
| #82 | [Epic] Reliability & Persistent Logging | — | ✅ Done |
| #83 | Logging core: structured logger, SQLite sink, and configuration | `feat/83-logging-core` | ✅ Done |
| #84 | Runtime event instrumentation: middleware access logs & prediction lifecycle | `feat/84-runtime-event-instrumentation` | ✅ Done |
| #85 | Deployment event instrumentation: CLI deployment lifecycle | `feat/85-deployment-event-instrumentation` | ✅ Done |
| #86 | `serveasy logs` CLI command: query interface for log store | `feat/86-logs-cli-command` | ✅ Done |

### v1.0 — Inference Playground ✅ Complete

| # | Title | Branch | Status |
|---|-------|--------|--------|
| #87 | Inference Playground — interactive testing UI | `feat/87-inference-playground` | ✅ Done |

### v1.0 — Security ✅ Complete

| # | Title | Branch | Status |
|---|-------|--------|--------|
| #42 | Path traversal in deploy via --name / --version flags | `fix/42-path-traversal` | ✅ Done |

### v1.0 — Binary Transport (backlog)

| # | Title | Branch | Status |
|---|-------|--------|--------|
| #104 | Native binary input transport (`_bytes` envelope) | `feat/104-bytes-envelope` | ✅ Done (moonshot) |

### v1.0 — Rename (backlog)

| # | Title | Branch | Status |
|---|-------|--------|--------|
| #105 | Rename project to ServEasy | `feat/105-rename-serveasy` | 🟡 Code, CLI, tests and docs renamed; Docker image build and `serveasy deploy` end-to-end not yet verified |

### v1.0 — Documentation & Positioning (backlog)

| # | Title | Branch | Status |
|---|-------|--------|--------|
| #88 | Reposition README and public docs for developer-first audience | `docs/88-reposition-developer-first` | ✅ Done (moonshot) |

### Proposed 2026-12 (no issue numbers yet)

*Not counted in the summary totals below. Create the issues, then replace `#TBD`.*

| # | Title | Status |
|---|-------|--------|
| #TBD | Rename top-level package `app` to `serveasy` and publish to PyPI (`pip install serveasy`). Detail in `current-priorities.md`. | ✅ Done locally (moonshot): package renamed, wheel verified in a clean venv. Publishing to PyPI is not done by design. |
| #TBD | Inspector: embedded component detection (component facts; three-level preprocessing resolution). | ✅ Done (moonshot): `components.py`, `pickle_scan.py` |
| #TBD | Embedded FastAPI integration: `mount_model(app, ...)` or a generated router. | ✅ Done (moonshot): `serveasy.embed.mount_models` |

### v1.1 — Packaging (backlog)

*artifact → deployment package → endpoint*

| # | Title | Branch | Status |
|---|-------|--------|--------|
| #60 | Add serveasy init command and deploy.yaml lifecycle | `feat/60-init-command-deploy-yaml` | ✅ Done (moonshot) |
| #26 | Add serveasy package command | `feat/26-package-command` | ✅ Done (moonshot) |
| #61 | Add inspection result cache by artifact hash | `feat/61-inspection-cache` | ✅ Done (moonshot) |
| #35 | Cache LLM generation results by artifact hash | `feat/35-llm-cache` | ✅ Done (moonshot) |

### v2 — Portability (backlog)

*deployment package → multiple targets*

| # | Title | Branch | Status |
|---|-------|--------|--------|
| #27 | Add serveasy export command | `feat/27-export-command` | ✅ Done (moonshot) |
| #62 | Add BaseDeploymentAdapter ABC and deployment lifecycle interface | `feat/62-deployment-adapter-base` | ✅ Done (moonshot) |
| #63 | Add local and Docker deployment adapters (Level 3 automated) | `feat/63-adapters-local-docker` | ✅ Done (moonshot) |
| #64 | Add Modal deployment adapter (Level 3 automated) | `feat/64-adapter-modal` | ✅ Done (moonshot) |
| #65 | Add Replicate deployment adapter (Level 2 guided) | `feat/65-adapter-replicate` | ✅ Done (moonshot) |
| #66 | Add --target flag to deploy command | `feat/66-deploy-target-flag` | ✅ Done (moonshot) |

### v2.1 — Developer Experience (backlog)

| # | Title | Branch | Status |
|---|-------|--------|--------|
| #36 | Extend LLM interpretation to suggest sample_input | `feat/36-suggest-sample-input` | ✅ Done (moonshot) |
| #28 | Add serveasy snippets command | `feat/28-snippets-command` | ✅ Done (moonshot) |
| #30 | Add --explain flag to deploy | `feat/30-explain-flag` | ✅ Done (moonshot) |
| #31 | Add POST /admin/reload endpoint | `feat/31-admin-reload` | ✅ Done (moonshot) |
| #32 | Add --dry-run flag to fix command | `feat/32-fix-dry-run` | ✅ Done (moonshot) |
| #33 | Add serveasy benchmark command | `feat/33-benchmark-command` | ✅ Done (moonshot) |
| #34 | Add GET /models/{name}/{version}/metadata endpoint | `feat/34-metadata-endpoint` | ✅ Done (moonshot) |

### v3 — Exposure (backlog)

*endpoint → public endpoint*

| # | Title | Branch | Status |
|---|-------|--------|--------|
| #68 | Add BaseExposureProvider ABC and exposure provider interface | `feat/68-exposure-provider-base` | ✅ Done (moonshot) |
| #69 | Add ngrok and cloudflared exposure providers | `feat/69-providers-ngrok-cloudflared` | ✅ Done (moonshot) |
| #70 | Add serveasy expose command | `feat/70-expose-command` | ✅ Done (moonshot) |
| #71 | Add --mode flag to deploy command (local / lan / public) | `feat/71-deploy-mode-flag` | ✅ Done (moonshot) |

### v4 — Intelligence (backlog)

*model → best deployment strategy*

| # | Title | Branch | Status |
|---|-------|--------|--------|
| #67 | Add target recommendation engine based on artifact metadata | `feat/67-target-recommender` | ✅ Done (moonshot) |

---

## Tier 3 — Observability & Infrastructure (backlog)

*Pre-existing issues from early project setup. Open on GitHub, not prioritized before freeze.*

| # | Title | Branch | Status |
|---|-------|--------|--------|
| #4 | Add Loki + Alloy to the observability stack for structured log aggregation | `feat/4-loki-alloy` | ✅ Done (moonshot) |
| #11 | Ship Prometheus alerting rules for key inference metrics | `feat/11-prometheus-alerting-rules` | ✅ Done (moonshot) |

---

## Tier 4 — Testing (backlog)

*Execution order: #96 → #95 → #97 → #98. Infrastructure first, then coverage, then integration, then reorganize.*

| # | Title | Branch | Status |
|---|-------|--------|--------|
| #96 | chore: consolidate test infrastructure and fixtures | `chore/96-test-infrastructure` | ✅ Done (moonshot) |
| #95 | test: cover untested production paths | `test/95-coverage-gaps` | ✅ Done (moonshot) |
| #97 | test: add integration and E2E test layer | `test/97-integration-e2e` | ✅ Done (moonshot) |
| #98 | chore: reorganize test suite by module | `chore/98-test-reorganization` | ✅ Done (moonshot) |

---

## CI & DevOps (all resolved)

| # | Title | Status |
|---|-------|--------|
| #1 | feat: Docker Compose support for full stack deployment | ✅ Done |
| #6 | Add CI workflow for pytest, coverage, and dependency audit | ✅ Done |
| #7 | Add CI workflow to build Docker image, smoke test, and Trivy scan | ✅ Done |
| #8 | Add CodeQL static analysis to CI for automated security scanning | ✅ Done |
| #9 | Docker Compose and Dockerfile container hygiene hardening | ✅ Done |
| #10 | Fail fast on misconfigured DATABASE_URL and REDIS_URL at startup | ✅ Done |
| #5 | Ship a pre-built Grafana dashboard for Prometheus metrics | ✅ Done |

---

## Summary

| Category | Done | Backlog | Total |
|---|---|---|---|
| Bugs | 12 | 0 | 12 |
| v1.0 Engine | 9 | 0 | 9 |
| v1.0 Logging | 5 | 0 | 5 |
| v1.0 Playground | 1 | 0 | 1 |
| v1.0 Security | 1 | 0 | 1 |
| v1.0 Binary Transport | 0 | 1 | 1 |
| v1.0 Rename | 0 | 1 | 1 |
| v1.0 Docs | 0 | 1 | 1 |
| v1.1 Packaging | 0 | 4 | 4 |
| v2 Portability | 0 | 6 | 6 |
| v2.1 DX | 0 | 7 | 7 |
| v3 Exposure | 0 | 4 | 4 |
| v4 Intelligence | 0 | 1 | 1 |
| Observability/Infra | 0 | 2 | 2 |
| Testing | 0 | 4 | 4 |
| CI & DevOps | 7 | 0 | 7 |
| **Total** | **35** | **31** | **66** |

---

## Reconciliation with known issues (2026-12)

Items marked Done above whose behaviour is still contradicted by `docs/reference/known-issues.md`. Treat them as reopened until the listed behaviour is fixed.

| # | Marked Done | What the code still does |
|---|---|---|
| #3 | Models visible to Docker, reload discovers new models | The image sets `MODELS_DIR` but the code never reads it (models come from `./models`). Reload reuses the already-imported `definition.py`, so edits need a restart. The arq worker has no reload. |
| #59 | Pickle safety gate | A pickle whose format is detected as `unknown` loads without `--allow-load`. `deploy` validation loads the artifact and runs generated code in the CLI process even when deserialization was declined. |
| #24 | `--yes` flag for CI mode | `--yes` without `--sample-input` fails unless the interpretation stage supplies a sample. |
| #5 | Grafana dashboard | The `job_queue_depth` panel is wrong with Redis (incremented by the API, decremented in the worker, so the scraped value only grows). Async jobs are not in the request, error or latency panels. |
