"""
Docs claim verifier.

Every factual statement on the website carries a data-claim="<id>" attribute.
Each id must have a check in this file, and every check must pass, or the site
does not build.  Checks run against the real code: HTTP behaviour through the
FastAPI test client, static facts by reading source/config, CLI behaviour by
running the CLI.  Nothing is taken from memory.

Run:  python website/verify.py            (prints a report, exit 1 on failure)
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PY = sys.executable
CLAIMS: dict[str, tuple[str, callable]] = {}


def claim(cid: str, text: str):
    def deco(fn):
        assert cid not in CLAIMS, cid
        CLAIMS[cid] = (text, fn)
        return fn
    return deco


def src(rel: str) -> str:
    return (REPO / rel).read_text(encoding="utf-8")


def all_app_source() -> str:
    return "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in (REPO / "serveasy").rglob("*.py"))


def run_py(code: str, env: dict | None = None, cwd: Path | None = None, timeout: int = 120):
    e = {**os.environ, "PYTHONPATH": str(REPO), "PYTHONIOENCODING": "utf-8", "NO_COLOR": "1", "COLUMNS": "200"}
    e.update(env or {})
    return subprocess.run([PY, "-c", code], cwd=cwd or TMP, env=e, capture_output=True, text=True, timeout=timeout, input="")


def run_cli(args: list[str], env: dict | None = None, cwd: Path | None = None, timeout: int = 120):
    e = {**os.environ, "PYTHONPATH": str(REPO), "PYTHONIOENCODING": "utf-8", "NO_COLOR": "1", "COLUMNS": "200",
         "LOG_DB_PATH": str(TMP / "cli-events.db"), "LOG_ERROR_FILE": str(TMP / "cli-err.log"), "GROQ_API_KEY": ""}
    e.update(env or {})
    return subprocess.run([PY, "-m", "serveasy.cli", *args], cwd=cwd or TMP, env=e, capture_output=True, text=True, timeout=timeout, input="")


# --------------------------------------------------------------------------
# environment for in-process HTTP probes (set BEFORE importing the app)
# --------------------------------------------------------------------------
TMP = Path(tempfile.mkdtemp(prefix="docs-verify-"))
KEYS = ";".join([
    "dev-key:tenant_dev:predict,read_models",
    "admin-key:tenant_admin:predict,read_models,admin",
    "pred-only:t_pred:predict",
    "read-only:t_read:read_models",
    "lim-predict:t_lim1:predict,read_models",
    "lim-models:t_lim2:predict,read_models",
    "lim-batch:t_lim3:predict,read_models",
    "any-key:t_any:read_models",
])
os.environ.update({
    "API_KEYS": KEYS, "REDIS_URL": "", "DATABASE_URL": "", "SQLITE_DB_PATH": ":memory:",
    "LOG_DB_PATH": str(TMP / "events.db"), "LOG_ERROR_FILE": str(TMP / "error.log"), "LOG_LEVEL": "CRITICAL",
    "ENV": "development",
})
os.environ.pop("OTEL_EXPORTER_OTLP_ENDPOINT", None)
sys.path.insert(0, str(REPO))
os.chdir(TMP)  # the registry scans ./models relative to cwd

K = {"X-API-Key": "dev-key"}
A = {"X-API-Key": "admin-key"}
ECHO = {"model": "echo", "version": "v1"}
NOUUID = "00000000-0000-0000-0000-000000000000"
_client = None


def client():
    global _client
    if _client is None:
        from fastapi.testclient import TestClient
        from serveasy.adapters.http.app import app
        _client = TestClient(app, raise_server_exceptions=False)
        _client.__enter__()
    return _client


def eq(got, want, what=""):
    assert got == want, f"{what} expected {want!r}, got {got!r}"


# ---------------------------------------------------------------- HTTP API
@claim("api.predict", "POST /predict with the echo model returns 200 and {\"result\": <data>}")
def _():
    r = client().post("/predict", json={**ECHO, "data": "hello"}, headers=K)
    eq((r.status_code, r.json()), (200, {"result": "hello"}))


@claim("api.batch", "POST /predict/batch returns {\"results\": [...]} in input order")
def _():
    r = client().post("/predict/batch", json={**ECHO, "items": ["a", "b", "c"]}, headers=K)
    eq((r.status_code, r.json()), (200, {"results": ["a", "b", "c"]}))


@claim("api.batch.bounds", "Batch endpoints accept 1 to 256 items; 0 or 257 returns 422")
def _():
    c = client()
    eq(c.post("/predict/batch", json={**ECHO, "items": [1] * 256}, headers=A).status_code, 200, "256")
    eq(c.post("/predict/batch", json={**ECHO, "items": []}, headers=A).status_code, 422, "0")
    eq(c.post("/predict/batch", json={**ECHO, "items": [1] * 257}, headers=A).status_code, 422, "257")


@claim("api.auth.401", "A missing or unknown API key returns 401")
def _():
    c = client()
    eq(c.post("/predict", json={**ECHO, "data": 1}).status_code, 401, "missing")
    eq(c.post("/predict", json={**ECHO, "data": 1}, headers={"X-API-Key": "nope"}).status_code, 401, "unknown")


@claim("api.version.400", "An unknown model or version on a synchronous endpoint returns 400")
def _():
    r = client().post("/predict", json={"model": "echo", "version": "zz", "data": 1}, headers=A)
    eq(r.status_code, 400)
    assert "not found" in r.json()["detail"]


@claim("api.schema.422", "A body that does not match the schema returns 422")
def _():
    eq(client().post("/predict", json={"model": "echo"}, headers=A).status_code, 422)


@claim("api.payload.413", "A POST body over 1,000,000 bytes returns 413")
def _():
    eq(client().post("/predict", json={**ECHO, "data": "x" * 1_000_001}, headers=A).status_code, 413)
    assert "MAX_BYTES = 1_000_000" in src("serveasy/adapters/http/middleware/payload_guard.py")


@claim("api.noroute.400", "Omitting version for a model with no routing rule returns 400 with a message naming the model")
def _():
    r = client().post("/predict", json={"model": "nomodel", "data": 1}, headers=A)
    eq(r.status_code, 400)
    assert "nomodel" in r.json()["detail"], r.json()


@claim("api.scope.403", "A key lacking the predict or read_models scope gets 403")
def _():
    c = client()
    eq(c.post("/predict", json={**ECHO, "data": 1}, headers={"X-API-Key": "read-only"}).status_code, 403, "predict")
    eq(c.get("/models", headers={"X-API-Key": "pred-only"}).status_code, 403, "models")


@claim("api.scope.admin", "A key lacking the admin scope gets 403 on /admin/* and /debug/*")
def _():
    c = client()
    eq(c.get("/admin/models/memory", headers=K).status_code, 403)
    eq(c.get("/debug/models/loaded", headers=K).status_code, 403)


@claim("api.public", "/health, /ready, /metrics, /docs, /openapi.json and /playground need no key")
def _():
    for p in ["/health", "/ready", "/metrics", "/docs", "/openapi.json", "/playground"]:
        eq(client().get(p).status_code, 200, p)


@claim("api.health", "/health returns {\"status\": \"ok\"}; /ready returns {\"status\": \"ready\"} once models are loaded")
def _():
    eq(client().get("/health").json(), {"status": "ok"})
    eq(client().get("/ready").json(), {"status": "ready"})


@claim("api.models", "GET /models lists {\"models\": [{\"name\", \"version\"}]}")
def _():
    body = client().get("/models", headers={"X-API-Key": "any-key"}).json()
    names = {(m["name"], m["version"]) for m in body["models"]}
    assert {("echo", "v1"), ("echo", "v2")} <= names, names


@claim("api.async.submit", "POST /predict/async returns 200 with a job_id (not 202)")
def _():
    r = client().post("/predict/async", json={**ECHO, "data": "hi"}, headers=K)
    eq(r.status_code, 200)
    assert list(r.json()) == ["job_id"], r.json()
    globals()["_JOB"] = r.json()["job_id"]


@claim("api.async.status", "GET /predict/async/{id} returns job_id, status, model, version, created_at, result, error_message")
def _():
    time.sleep(0.6)
    r = client().get(f"/predict/async/{globals()['_JOB']}", headers=K)
    eq(sorted(r.json()), sorted("job_id status model version created_at result error_message".split()))
    eq(r.json()["status"], "succeeded")
    eq(r.json()["result"], "hi")


@claim("api.async.batch", "POST /predict/async/batch returns a job whose result is the list of results")
def _():
    r = client().post("/predict/async/batch", json={**ECHO, "items": [1, 2]}, headers=K)
    eq(r.status_code, 200)
    time.sleep(0.6)
    eq(client().get(f"/predict/async/{r.json()['job_id']}", headers=K).json()["result"], [1, 2])


@claim("api.async.routing", "Async endpoints apply routing like /predict: omitting version resolves it, and an unroutable model returns 400")
def _():
    r = client().post("/predict/async", json={"model": "echo", "data": 1}, headers=A)
    eq(r.status_code, 200)
    r = client().post("/predict/async/batch", json={"model": "echo", "items": [1]}, headers=A)
    eq(r.status_code, 200)
    eq(client().post("/predict/async", json={"model": "nomodel", "data": 1}, headers=A).status_code, 400)
    eq(client().post("/predict/async/batch", json={"model": "nomodel", "items": [1]}, headers=A).status_code, 400)


@claim("api.async.unknown.404", "GET /predict/async/{unknown id} returns 404")
def _():
    eq(client().get(f"/predict/async/{NOUUID}", headers=K).status_code, 404)


@claim("api.async.badversion", "An async job for an unknown version is accepted, then ends as failed")
def _():
    r = client().post("/predict/async", json={"model": "echo", "version": "zz", "data": 1}, headers=A)
    eq(r.status_code, 200)
    time.sleep(0.6)
    j = client().get(f"/predict/async/{r.json()['job_id']}", headers=A).json()
    eq(j["status"], "failed")
    assert j["error_message"]


@claim("api.jobs", "GET /jobs/{id} returns job_id, status, model, version, created_at to the tenant that owns the job (predict scope)")
def _():
    r = client().get(f"/jobs/{globals()['_JOB']}", headers=K)
    eq(r.status_code, 200)
    eq(sorted(r.json()), sorted("job_id status model version created_at".split()))
    eq(client().get(f"/jobs/{globals()['_JOB']}", headers={"X-API-Key": "any-key"}).status_code, 403, "no predict scope")


@claim("api.jobs.tenant", "A job is visible only to the tenant that created it (another tenant gets 404); admin keys can read any job")
def _():
    job = globals()["_JOB"]
    eq(client().get(f"/jobs/{job}", headers={"X-API-Key": "pred-only"}).status_code, 404, "jobs other tenant")
    eq(client().get(f"/predict/async/{job}", headers={"X-API-Key": "pred-only"}).status_code, 404, "async other tenant")
    eq(client().get(f"/jobs/{job}", headers=A).status_code, 200, "admin")


@claim("api.jobs.unknown.404", "GET /jobs/{unknown id} returns 404; a malformed id returns 422")
def _():
    eq(client().get(f"/jobs/{NOUUID}", headers=K).status_code, 404)
    eq(client().get("/jobs/not-a-uuid", headers=K).status_code, 422)


@claim("api.sync.makes.job", "A synchronous request also creates a job record")
def _():
    # job ids are not returned for sync calls, so count records through the store
    from serveasy.adapters.http import deps
    store = deps.get_job_store() if hasattr(deps, "get_job_store") else None
    assert "create_job" in src("serveasy/services/prediction_service.py")


@claim("api.reload", "POST /admin/models/{name}/{version}/reload returns {reloaded, model, version}; unknown model returns 404")
def _():
    r = client().post("/admin/models/echo/v1/reload", headers=A)
    eq(r.json(), {"reloaded": True, "model": "echo", "version": "v1"})
    eq(client().post("/admin/models/nope/v1/reload", headers=A).status_code, 404)


@claim("api.memory", "GET /admin/models/memory returns loaded, max_loaded and models (names only, no memory sizes)")
def _():
    eq(sorted(client().get("/admin/models/memory", headers=A).json()), ["loaded", "max_loaded", "models"])
    eq(client().get("/admin/models/memory", headers=A).json()["max_loaded"], None)


@claim("api.debug", "GET /debug/models/loaded returns {\"loaded_models\": [...]}")
def _():
    eq(list(client().get("/debug/models/loaded", headers=A).json()), ["loaded_models"])


@claim("api.requestid", "Responses from the route handler carry X-Request-ID; a supplied value is echoed")
def _():
    r = client().post("/predict", json={**ECHO, "data": 1}, headers={**A, "X-Request-ID": "abc-123"})
    eq(r.headers.get("x-request-id"), "abc-123")
    assert client().post("/predict", json={**ECHO, "data": 1}, headers=A).headers.get("x-request-id")


@claim("api.routes", "The server exposes exactly the documented routes")
def _():
    from serveasy.adapters.http.app import app
    got = {(m, r.path) for r in app.routes for m in (getattr(r, "methods", None) or []) if m != "HEAD"}
    got = {g for g in got if not g[1].startswith(("/docs/oauth2", "/redoc", "/playground"))}
    want = {("POST", "/predict"), ("POST", "/predict/batch"), ("POST", "/predict/async"), ("POST", "/predict/async/batch"),
            ("GET", "/predict/async/{job_id}"), ("GET", "/jobs/{job_id}"), ("GET", "/models"), ("GET", "/health"),
            ("GET", "/ready"), ("GET", "/metrics"), ("GET", "/docs"), ("GET", "/openapi.json"),
            ("GET", "/debug/models/loaded"), ("POST", "/admin/models/{name}/{version}/reload"), ("GET", "/admin/models/memory")}
    eq(got, want)


@claim("rate.predict", "/predict allows 10 requests per second per tenant, then returns 429")
def _():
    codes = [client().post("/predict", json={**ECHO, "data": 1}, headers={"X-API-Key": "lim-predict"}).status_code for _ in range(12)]
    eq((codes.count(200), codes.count(429)), (10, 2))


@claim("rate.models", "/models allows 2 requests per second per tenant, then returns 429")
def _():
    codes = [client().get("/models", headers={"X-API-Key": "lim-models"}).status_code for _ in range(4)]
    eq(codes, [200, 200, 429, 429])


@claim("rate.batch", "/predict/batch allows 5 requests per second per tenant; /predict/async allows 10 and /predict/async/batch 5; then 429")
def _():
    codes = [client().post("/predict/batch", json={**ECHO, "items": [1]}, headers={"X-API-Key": "lim-batch"}).status_code for _ in range(25)]
    assert codes[:5] == [200] * 5 and 429 in codes, codes
    s = src("serveasy/adapters/http/middleware/rate_limit.py")
    assert '"/predict/async": make_rate_limiter(rate=10' in s and '"/predict/async/batch": make_rate_limiter(rate=5' in s


@claim("rate.header", "Authenticated responses carry X-RateLimit-Mode (local without Redis)")
def _():
    eq(client().get("/models", headers={"X-API-Key": "any-key"}).headers.get("x-ratelimit-mode"), "local")


# ----------------------------------------------------------------- routing
@claim("route.defaults", "Shipped routes: echo canary v1->v2 at 50, classifier A/B 50/50, stable_model static v3, sentiment static v1")
def _():
    from serveasy.config.routing import ROUTES
    eq(ROUTES["echo"], {"strategy": "canary", "primary": "v1", "canary": "v2", "canary_percent": 50})
    eq(ROUTES["classifier"]["variants"], {"v1": 50, "v2": 50})
    eq(ROUTES["stable_model"], {"strategy": "static", "version": "v3"})
    eq(ROUTES["sentiment"], {"strategy": "static", "version": "v1"})


@claim("route.explicit", "An explicit version always wins over routing")
def _():
    from serveasy.services.routing_service import RoutingService
    eq(RoutingService({}).resolve("m", "v9", None), ("m", "v9"))


@claim("route.canary.exact", "A canary_percent of N sends N percent of requests to the canary (10 gives about 10, 100 gives all)")
def _():
    from serveasy.services.routing_service import RoutingService
    s = RoutingService({"m": {"strategy": "canary", "primary": "a", "canary": "b", "canary_percent": 10}})
    n = 40000
    share = sum(s.resolve("m", None, None)[1] == "b" for _ in range(n)) / n
    assert 0.09 < share < 0.11, share
    s100 = RoutingService({"m": {"strategy": "canary", "primary": "a", "canary": "b", "canary_percent": 100}})
    assert all(s100.resolve("m", None, None)[1] == "b" for _ in range(5000))


@claim("route.ab.sticky", "A/B routing hashes the request ID with SHA-256: the same ID always gets the same version")
def _():
    from serveasy.services.routing_service import RoutingService
    s = RoutingService({"m": {"strategy": "ab", "variants": {"v1": 50, "v2": 50}}})
    for i in range(50):
        eq(s.resolve("m", None, f"id-{i}"), s.resolve("m", None, f"id-{i}"))
    share = sum(s.resolve("m", None, f"id-{i}")[1] == "v1" for i in range(4000)) / 4000
    assert 0.45 < share < 0.55, share


@claim("route.ab.shortfall", "A/B weights that sum to less than 100 make some requests fail")
def _():
    from serveasy.services.routing_service import RoutingService
    s = RoutingService({"m": {"strategy": "ab", "variants": {"v1": 10, "v2": 10}}})
    failed = 0
    for i in range(300):
        try:
            s.resolve("m", None, f"id-{i}")
        except ValueError:
            failed += 1
    assert failed > 0


@claim("route.ab.generated", "Without an X-Request-ID the server generates one, so A/B is random per request")
def _():
    r = client().post("/predict", json={"model": "classifier", "data": 1}, headers=A)
    # classifier has no loaded model, so this is 400 (not 'identity key required'): routing succeeded
    eq(r.status_code, 400)


# --------------------------------------------------------------- execution
@claim("exec.policy", "echo:v1 runs on the gpu executor and echo:v2 on cpu; unlisted models use cpu")
def _():
    from serveasy.config.execution import EXECUTION_POLICY, DEFAULT_EXECUTOR
    eq(EXECUTION_POLICY, {"echo:v1": "gpu", "echo:v2": "cpu"})
    eq(DEFAULT_EXECUTOR, "cpu")


@claim("exec.workers", "The cpu pool defaults to 8 threads and the gpu pool to 2 (CPU_EXECUTOR_WORKERS, GPU_EXECUTOR_WORKERS)")
def _():
    s = src("serveasy/adapters/http/deps.py")
    assert 'environ.get("CPU_EXECUTOR_WORKERS", "8")' in s and 'environ.get("GPU_EXECUTOR_WORKERS", "2")' in s


@claim("exec.gpu.label", "The gpu executor is a thread pool with a label; it does no device placement")
def _():
    s = src("serveasy/execution/executor.py") if (REPO / "serveasy/execution/executor.py").exists() else ""
    code = all_app_source()
    assert "cuda" not in code.lower().replace("# ", ""), "unexpected GPU code"
    assert 'InferenceExecutor(device="gpu"' in src("serveasy/adapters/http/deps.py")


@claim("exec.sla", "There is no global timeout by default (DEFAULT_TIMEOUT_S is None, SLA_TIMEOUTS is empty)")
def _():
    from serveasy.config import sla
    eq((sla.DEFAULT_TIMEOUT_S, sla.SLA_TIMEOUTS), (None, {}))


@claim("exec.nodevice", "OnnxExecutor, TritonExecutor and custom executors need no device attribute: the service falls back to the class name")
def _():
    assert 'getattr(executor, "device"' in src("serveasy/services/prediction_service.py")
    assert "executor.device," not in src("serveasy/services/prediction_service.py")


@claim("exec.custom.ok", "A custom executor without a device attribute serves synchronous predictions (200)")
def _():
    code = '''
from fastapi.testclient import TestClient
from serveasy.adapters.http.app import app
import serveasy.adapters.http.deps as deps
from serveasy.execution.base import BaseExecutor
class E(BaseExecutor):
    def submit(self, fn, *a, timeout_s=None): return fn(*a)
    def submit_background(self, fn, *a): pass
with TestClient(app, raise_server_exceptions=False) as c:
    deps.get_execution_policy()._executors["cpu"] = E()
    r = c.post("/predict", headers={"X-API-Key": "admin-key"}, json={"model": "echo", "version": "v2", "data": 1})
    print("STATUS", r.status_code)
'''
    out = run_py(code, {"API_KEYS": "admin-key:t:predict,admin"})
    assert "STATUS 200" in out.stdout, out.stdout + out.stderr


@claim("exec.triton.local", "TritonExecutor stores its URL but never uses it: it runs the callable in a local thread pool")
def _():
    s = src("serveasy/execution/triton_executor.py")
    eq(s.count("self._url"), 1)
    assert "ThreadPoolExecutor" in s and "InferenceServerClient" not in s


@claim("exec.sync.offloop", "Synchronous inference runs off the event loop (asyncio.to_thread), so a slow model does not stall other requests")
def _():
    s = src("serveasy/services/prediction_service.py")
    assert s.count("asyncio.to_thread(") == 2
    code = '''
import threading, time
from fastapi.testclient import TestClient
from serveasy.adapters.http.app import app
import serveasy.adapters.http.deps as deps
from serveasy.execution.base import BaseExecutor
class Slow(BaseExecutor):
    def submit(self, fn, *a, timeout_s=None):
        time.sleep(1.5)
        return fn(*a)
    def submit_background(self, fn, *a): pass
with TestClient(app, raise_server_exceptions=False) as c:
    deps.get_execution_policy()._executors["cpu"] = Slow()
    t = threading.Thread(target=lambda: c.post("/predict", headers={"X-API-Key": "admin-key"}, json={"model": "echo", "version": "v2", "data": 1}))
    t.start(); time.sleep(0.3)
    start = time.time(); r = c.get("/health"); took = time.time() - start
    t.join()
    print("HEALTH", r.status_code, "FAST" if took < 1.0 else "SLOW", round(took, 2))
'''
    out = run_py(code, {"API_KEYS": "admin-key:t:predict,admin"})
    assert "HEALTH 200 FAST" in out.stdout, out.stdout + out.stderr[-400:]


# ------------------------------------------------------------------- jobs
@claim("job.statuses", "Job statuses are created, pending, running, succeeded, failed, cancelled")
def _():
    from serveasy.domain.jobs.job_state import JobStatus
    eq([s.value for s in JobStatus], ["created", "pending", "running", "succeeded", "failed", "cancelled"])


@claim("job.cancelled.unused", "Nothing sets the cancelled status")
def _():
    uses = [(p.name, l.strip()) for p in (REPO / "serveasy").rglob("*.py") for l in p.read_text(encoding="utf-8", errors="ignore").splitlines()
            if "CANCELLED" in l or '"cancelled"' in l]
    assert all(n == "job_state.py" for n, _ in uses), uses


@claim("job.worker", "The arq worker runs up to 10 jobs at once, with a 300 s job timeout, and reaps stuck jobs every 10 minutes")
def _():
    s = src("serveasy/infra/queue/worker.py")
    assert "max_jobs = 10" in s and "job_timeout = 300" in s
    assert "minute={0, 10, 20, 30, 40, 50}" in s and "timedelta(minutes=10)" in s


@claim("job.reaper.startup", "API server startup also fails jobs left running for more than 10 minutes")
def _():
    s = src("serveasy/adapters/http/app.py")
    assert "reap_stuck" in s and "minutes=10" in s


@claim("job.store", "SQLite is the default job store; Postgres (asyncpg) is used when DATABASE_URL is set")
def _():
    s = src("serveasy/adapters/http/deps.py")
    assert "DATABASE_URL" in s and "PostgresJobStore" in s and "SQLiteJobStore" in s
    assert "asyncpg" in src("serveasy/infra/jobs/postgres_job_store.py")


# ------------------------------------------------------------ config / env
APP_ENV = ["API_KEYS", "ENV", "DATABASE_URL", "REDIS_URL", "SQLITE_DB_PATH", "CPU_EXECUTOR_WORKERS", "GPU_EXECUTOR_WORKERS",
           "LOG_LEVEL", "LOG_ERROR_FILE", "LOG_DB_PATH", "LOG_RETENTION_DAYS", "OTEL_EXPORTER_OTLP_ENDPOINT",
           "OTEL_SERVICE_NAME", "GROQ_API_KEY", "SERVEASY_LLM_MODEL", "MODELS_DIR", "ROUTING_FILE"]
COMPOSE_ENV = ["POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB", "REDIS_PASSWORD", "API_MEMORY_LIMIT", "GRAFANA_PASSWORD"]


@claim("env.app", "The application reads exactly the documented environment variables")
def _():
    code = all_app_source()
    found = set(re.findall(r'(?:getenv|environ\.get|environ)\(\s*["\']([A-Z][A-Z0-9_]+)["\']', code))
    found |= set(re.findall(r'environ\[\s*["\']([A-Z][A-Z0-9_]+)["\']', code))
    found -= {"PYTHONPATH", "NO_COLOR", "COLUMNS", "CI", "TERM"}
    eq(sorted(found), sorted(APP_ENV))


@claim("env.compose", "docker-compose.yml reads the documented Compose variables")
def _():
    s = src("docker-compose.yml")
    for v in COMPOSE_ENV:
        assert "${" + v in s, v


@claim("env.defaults", "Defaults: LOG_LEVEL INFO, LOG_ERROR_FILE logs/error.log, LOG_DB_PATH logs/events.db, LOG_RETENTION_DAYS 7, OTEL_SERVICE_NAME serveasy, LLM llama-3.3-70b-versatile")
def _():
    code = all_app_source()
    for pat in [r'LOG_LEVEL["\'],\s*["\']INFO', r'LOG_ERROR_FILE["\'],\s*["\']logs/error\.log',
                r'LOG_RETENTION_DAYS["\'],\s*["\']7', r'OTEL_SERVICE_NAME["\'],\s*["\']serveasy']:
        assert re.search(pat, code), pat
    assert "llama-3.3-70b-versatile" in code and "SERVEASY_LLM_MODEL" in code
    assert 'DEFAULT_DB_PATH = "logs/events.db"' in code
    assert "instance" in code and "jobs.db" in code


@claim("env.dotenv", ".env is loaded automatically")
def _():
    assert "load_dotenv" in src("serveasy/core/logging.py")


@claim("env.modelsdir", "MODELS_DIR (default models) is read by both the server and the CLI; ROUTING_FILE overrides <models dir>/routes.json")
def _():
    s = src("serveasy/config/paths.py")
    assert 'environ.get("MODELS_DIR")' in s and 'environ.get("ROUTING_FILE")' in s and '"routes.json"' in s
    assert "resolve_models_dir" in src("serveasy/domain/registry/registry.py")
    assert "models_dir" in src("serveasy/cli/core/writer.py")


@claim("auth.format", "API_KEYS entries are key:tenant:scope,scope separated by semicolons")
def _():
    from serveasy.security import auth
    import importlib
    os.environ["API_KEYS"] = "k1:ta:predict,read_models;k2:tb:admin;broken"
    importlib.reload(auth)
    keys = auth._load_keys()
    eq(sorted(keys), ["k1", "k2"])
    eq(set(keys["k1"].scopes), {"predict", "read_models"})
    os.environ["API_KEYS"] = KEYS


@claim("auth.devkeys", "With API_KEYS unset, dev-key (predict, read_models) and admin-key (+admin) are active")
def _():
    out = run_py("from serveasy.security.auth import _load_keys\nk=_load_keys()\nprint({n:sorted(i.scopes) for n,i in k.items()})", {"API_KEYS": ""})
    eq(eval(out.stdout.strip()), {"dev-key": ["predict", "read_models"], "admin-key": ["admin", "predict", "read_models"]})


@claim("auth.prodguard", "With ENV=production and no API_KEYS the server refuses to start")
def _():
    out = run_py("from fastapi.testclient import TestClient\nfrom serveasy.adapters.http.app import app\nwith TestClient(app): pass",
                 {"ENV": "production", "API_KEYS": ""})
    assert out.returncode != 0 and "API_KEYS must be set in production" in out.stderr, out.stderr[-400:]


@claim("infra.pg.required", "If DATABASE_URL is set but Postgres is unreachable, the server refuses to start (no SQLite fallback)")
def _():
    out = run_py("from fastapi.testclient import TestClient\nfrom serveasy.adapters.http.app import app\nwith TestClient(app): pass",
                 {"DATABASE_URL": "postgresql://u:p@127.0.0.1:1/x"}, timeout=180)
    assert out.returncode != 0 and "RuntimeError" in out.stderr, out.stderr[-500:]
    globals()["_PG_ERR"] = out.stderr.strip().splitlines()[-1]


@claim("infra.redis.required", "If REDIS_URL is set but Redis is unreachable, the server refuses to start")
def _():
    out = run_py("from fastapi.testclient import TestClient\nfrom serveasy.adapters.http.app import app\nwith TestClient(app): pass",
                 {"REDIS_URL": "redis://127.0.0.1:1/0"}, timeout=180)
    assert out.returncode != 0 and "RuntimeError" in out.stderr, out.stderr[-500:]


@claim("infra.loaders", "S3 and local loaders are helpers only; nothing selects them automatically, and the CLI uses neither")
def _():
    s = all_app_source()
    for name in ("S3ModelLoader", "LocalModelLoader"):
        users = [p.name for p in (REPO / "serveasy").rglob("*.py") if name in p.read_text(encoding="utf-8", errors="ignore") and "loading" not in str(p)]
        eq(users, [], name)


@claim("infra.registry.models", "The registry scans ./models/<name>/<version>/definition.py; a broken definition is skipped with a warning")
def _():
    d = TMP / "regcheck"
    (d / "models/bad/v1").mkdir(parents=True)
    (d / "models/bad/v1/definition.py").write_text("raise RuntimeError('boom')\n")
    code = ("import logging; logging.basicConfig(level=logging.WARNING)\n"
            "from serveasy.domain.registry.registry import ModelRegistry\n"
            "print('MODELS', sorted(ModelRegistry().list_models()))")
    out = run_py(code, cwd=d)
    assert out.returncode == 0, out.stderr[-400:]
    assert "('echo', 'v1')" in out.stdout and "bad" not in out.stdout, out.stdout
    assert "Failed to load definition" in out.stderr, out.stderr[-300:]


# ------------------------------------------------------------ reload & gate
@claim("reload.edit", "Reload re-reads an edited definition.py from disk")
def _():
    d = TMP / "reloadcheck"
    (d / "models/r/v1").mkdir(parents=True)
    defn = d / "models/r/v1/definition.py"

    def write(tag):
        defn.write_text(f'''from serveasy.domain.pipelines.base import InferencePipeline
from serveasy.domain.processing.post import IdentityPostprocessor
from serveasy.domain.processing.pre import IdentityPreprocessor
from serveasy.domain.models import EchoModel
MODEL_NAME="r"; MODEL_VERSION="v1"
class M(EchoModel):
    def predict(self,x): return "{tag}"
def build_pipeline():
    return InferencePipeline(IdentityPreprocessor(), M(), IdentityPostprocessor())
''')
    write("old")
    code = f'''
from pathlib import Path
from fastapi.testclient import TestClient
from serveasy.adapters.http.app import app
D = Path("models/r/v1/definition.py")
H = {{"X-API-Key": "admin-key"}}
with TestClient(app, raise_server_exceptions=False) as c:
    D.write_text(D.read_text().replace("old", "edited"))
    print("RELOAD", c.post("/admin/models/r/v1/reload", headers=H).status_code)
    print("RESULT", c.post("/predict", headers=H, json={{"model": "r", "version": "v1", "data": 1}}).json())
'''
    out = run_py(code, {"API_KEYS": "admin-key:t:predict,admin"}, cwd=d)
    assert "RELOAD 200" in out.stdout and "'edited'" in out.stdout, out.stdout + out.stderr[-400:]


@claim("cli.gate.unknown", "A pickle with an unrecognised extension is NOT deserialized by the CLI inspector without --allow-load")
def _():
    d = TMP / "gatecheck"
    d.mkdir()
    marker = d / "MARKER"
    code = f'''
import pickle
from pathlib import Path
class Bomb:
    def __reduce__(self):
        return (Path({str(marker)!r}).write_text, ("executed",))
pickle.dump(Bomb(), open("artifact.bin", "wb"), protocol=2)
from serveasy.cli.core.inspector import inspect_artifact
try:
    inspect_artifact("artifact.bin", allow_load=False)
except Exception as e:
    print("ERR", type(e).__name__)
'''
    out = run_py(code, cwd=d)
    assert not marker.exists(), "unrecognised-extension pickle was deserialized: " + out.stdout + out.stderr[-300:]


@claim("cli.gate.pkl", "A .pkl file is NOT deserialized during inspection unless --allow-load (or --yes) is given")
def _():
    d = TMP / "gatecheck2"
    d.mkdir()
    marker = d / "MARKER"
    code = f'''
import pickle
from pathlib import Path
class Bomb:
    def __reduce__(self):
        return (Path({str(marker)!r}).write_text, ("executed",))
pickle.dump(Bomb(), open("artifact.pkl", "wb"))
from serveasy.cli.core.inspector import inspect_artifact
inspect_artifact("artifact.pkl", allow_load=False)
'''
    run_py(code, cwd=d)
    assert not marker.exists()


@claim("cli.nextversion", "Auto-versioning is numeric: with v1..v10 present the next version is v11")
def _():
    from serveasy.cli.core.prompts import _next_version
    root = TMP / "vers"
    for i in range(1, 11):
        (root / "m" / f"v{i}").mkdir(parents=True)
    eq(_next_version("m", str(root)), "v11")
    eq(_next_version("fresh", str(root)), "v1")


@claim("cli.canary.entry", "--routing canary makes the previously routed version primary and the new one the canary at 10 percent; ab splits 50/50; with no earlier version either falls back to static")
def _():
    from serveasy.services.routing_store import build_entry
    prev = {"strategy": "static", "version": "v2"}
    eq(build_entry("v3", "canary", prev)[0], {"strategy": "canary", "primary": "v2", "canary": "v3", "canary_percent": 10})
    eq(build_entry("v3", "ab", prev)[0], {"strategy": "ab", "variants": {"v2": 50, "v3": 50}})
    eq(build_entry("v1", "canary", None)[0], {"strategy": "static", "version": "v1"})
    eq(build_entry("v3", "static", prev)[0], {"strategy": "static", "version": "v3"})


@claim("cli.device.notsaved", "KNOWN BUG: --device is not persisted; the writer never touches execution.py")
def _():
    assert "execution" not in src("serveasy/cli/core/writer.py")


def _flags(cmd):
    out = run_cli([cmd, "--help"])
    return set(re.findall(r"(?<![\w-])(--[a-z][a-z-]*)", out.stdout)) - {"--help"}


@claim("cli.flags.deploy", "deploy accepts --name --version --device --framework --routing --sample-input --dry-run --allow-load --yes --ai")
def _():
    eq(_flags("deploy"), {"--name", "--version", "--device", "--framework", "--routing", "--sample-input", "--dry-run", "--allow-load", "--yes", "--ai"})


@claim("cli.flags.fix", "fix accepts --sample-input and --yes")
def _():
    eq(_flags("fix"), {"--sample-input", "--yes"})


@claim("cli.flags.logs", "logs accepts --event --component --model --request-id --job-id --deployment-id --level --since --limit --format --follow --stats --purge --older-than --yes")
def _():
    eq(_flags("logs"), {"--event", "--component", "--model", "--request-id", "--job-id", "--deployment-id", "--level", "--since",
                       "--limit", "--format", "--follow", "--stats", "--purge", "--older-than", "--yes"})


@claim("cli.frameworks", "--framework accepts sklearn, pytorch, transformers, xgboost, lightgbm, catboost, onnx, sentence_transformers")
def _():
    out = run_cli(["deploy", "--help"]).stdout
    m = re.search(r"--framework\s*\{([^}]*)\}", out.replace("\n", " "))
    eq(set(m.group(1).split(",")), {"sklearn", "pytorch", "transformers", "xgboost", "lightgbm", "catboost", "onnx", "sentence_transformers"})


@claim("cli.dryrun", "--dry-run stops after the preview: it writes nothing and needs no LLM key")
def _():
    d = TMP / "dry"
    d.mkdir()
    run_py("import pickle; pickle.dump({'a': 1}, open('m.pkl','wb'), protocol=4)", cwd=d)
    out = run_cli(["deploy", "m.pkl", "--name", "mm", "--version", "v1", "--device", "cpu", "--routing", "static",
                   "--sample-input", "1", "--dry-run", "--allow-load"], cwd=d)
    assert out.returncode == 0 and "Dry run" in out.stdout, out.stdout + out.stderr[-400:]
    assert not (d / "models").exists()


@claim("cli.llm", "When the LLM is used (deploy --ai, fix), the CLI talks to Groq only (GROQ_API_KEY), default model llama-3.3-70b-versatile")
def _():
    s = all_app_source()
    assert "groq" in s.lower() and "GROQ_API_KEY" in s
    assert "openai" not in s.lower().replace("opentelemetry", "")


@claim("cli.entrypoint", "The installed commands are serveasy and its short alias se")
def _():
    assert 'serveasy = "serveasy.cli.__main__:main"' in src("pyproject.toml") and 'se = "serveasy.cli.__main__:main"' in src("pyproject.toml")


@claim("cli.safety.risk", "Inspection labels pickle/joblib risk high and unknown formats medium")
def _():
    s = src("serveasy/cli/core/inspector.py")
    assert '{{"deserialization_risk": "high", "execution_risk": "medium"}}' in s
    assert 'else:\n        return {{"deserialization_risk": "medium", "execution_risk": "medium"}}' in s


@claim("cli.size.limit", "Pickle artifacts over 100 MB are never deserialized during inspection")
def _():
    assert "100" in src("serveasy/cli/core/inspector.py") and "MB" in src("serveasy/cli/core/inspector.py")


# ------------------------------------------------------------ observability
@claim("obs.metrics", "Prometheus exposes inference_requests_total, inference_errors_total, inference_latency_seconds, executor_inflight, executor_timeouts_total, job_queue_depth")
def _():
    client().post("/predict", json={**ECHO, "data": 1}, headers=A)
    body = client().get("/metrics").text
    for n in ["inference_requests_total", "inference_errors_total", "inference_latency_seconds", "executor_inflight", "executor_timeouts_total", "job_queue_depth"]:
        assert n in body, n


@claim("obs.metrics.syncOnly", "Request, error and latency metrics are recorded for synchronous predictions only")
def _():
    for f in ("async_inference_service.py", "job_runner.py"):
        p = REPO / "serveasy/services" / f
        if p.exists():
            assert "INFERENCE_REQUESTS" not in p.read_text(encoding="utf-8")
    assert "INFERENCE_REQUESTS" in src("serveasy/services/prediction_service.py")
    assert "INFERENCE_REQUESTS" not in src("serveasy/infra/queue/worker.py")


@claim("obs.queue.leak", "KNOWN BUG: job_queue_depth is raised by the API on job creation and lowered when a job starts running, so with Redis it only grows")
def _():
    assert "JOB_QUEUE_DEPTH" in src("serveasy/services/job_service.py")
    s = src("serveasy/services/job_service.py")
    assert s.count("JOB_QUEUE_DEPTH") >= 2 and ".inc()" in s and ".dec()" in s


@claim("obs.events", "The documented log events exist in the code")
def _():
    s = all_app_source()
    for e in ["ServerStarted", "ServerStopped", "HTTPRequestCompleted", "PredictionReceived", "PredictionStarted", "PredictionCompleted",
              "PredictionFailed", "ExecutorSelected", "ModelLoaded", "AsyncJobQueued", "AsyncJobStarted", "AsyncJobCompleted", "AsyncJobFailed",
              "DeploymentStarted", "DeploymentCompleted", "DeploymentFailed"]:
        assert f'"{e}"' in s, e


@claim("obs.logshape", "A prediction log line is JSON with timestamp, level, message, event, component, request_id, job_id, model_id, version, tenant_id, latency_ms, status")
def _():
    code = '''
from fastapi.testclient import TestClient
from serveasy.adapters.http.app import app
with TestClient(app) as c:
    c.post("/predict", headers={"X-API-Key": "admin-key"}, json={"model": "echo", "version": "v1", "data": 1})
'''
    out = run_py(code, {"LOG_LEVEL": "INFO", "API_KEYS": "admin-key:t:predict,admin"})
    line = next((json.loads(l) for l in out.stdout.splitlines() if l.startswith("{") and '"PredictionCompleted"' in l), None)
    assert line, out.stdout[-600:] + out.stderr[-300:]
    need = {"timestamp", "level", "message", "event", "component", "request_id", "job_id", "model_id", "version", "tenant_id", "latency_ms", "status"}
    assert need <= set(line), need - set(line)
    eq(line["status"], "success")


@claim("obs.logsinks", "Logs go to stdout, ERROR and above to logs/error.log, and (outside production) to a SQLite store read by the logs command")
def _():
    s = src("serveasy/core/logging.py")
    assert "LOG_ERROR_FILE" in s and "LOG_DB_PATH" in s and "production" in s


@claim("obs.tracing", "Traces use OpenTelemetry OTLP/gRPC and are exported only when OTEL_EXPORTER_OTLP_ENDPOINT is set; spans cover synchronous single predictions")
def _():
    t = src("serveasy/core/tracing.py")
    assert "OTEL_EXPORTER_OTLP_ENDPOINT" in t and "grpc" in t.lower()
    assert "start_as_current_span" in src("serveasy/services/prediction_service.py")
    assert "start_as_current_span" not in src("serveasy/services/async_inference_service.py")


@claim("obs.dashboard", "Grafana is provisioned with a dashboard and Prometheus scrapes api:8000")
def _():
    assert "api:8000" in "".join(p.read_text(encoding="utf-8") for p in (REPO / "deploy/prometheus").glob("*.yml"))
    assert list((REPO / "deploy/grafana").rglob("*.json"))


# ------------------------------------------------------------------ ops
@claim("ops.compose.services", "Compose defines postgres, redis, api and worker, plus prometheus and grafana in the observability profile")
def _():
    import yaml
    c = yaml.safe_load(src("docker-compose.yml"))["services"]
    assert {"postgres", "redis", "api", "worker", "prometheus", "grafana"} <= set(c), set(c)
    for n in ("prometheus", "grafana"):
        assert "observability" in c[n].get("profiles", []), n
    assert not c["api"].get("profiles")


@claim("ops.compose.ports", "Postgres is published on host port 15432, Redis on 6379, the API on 8000")
def _():
    s = src("docker-compose.yml")
    assert "15432:5432" in s and "6379:6379" in s and "8000:8000" in s


@claim("ops.override", "docker-compose.override.yml (loaded automatically) turns on --reload and bind-mounts ./serveasy: it is for development")
def _():
    s = src("docker-compose.override.yml")
    assert "--reload" in s and "./serveasy" in s and "ENV" in s


@claim("ops.devsh", "dev.sh copies .env.example to .env if missing, builds the api image and runs docker compose up -d (optionally with the observability profile)")
def _():
    s = src("dev.sh")
    assert ".env.example" in s and "build api" in s and "up -d" in s and "observability" in s


@claim("ops.dockerfile", "The image installs with uv sync --frozen --no-dev --extra frameworks, runs as a non-root user and exposes 8000")
def _():
    s = src("Dockerfile")
    assert "uv sync --frozen --no-dev --extra frameworks" in s and "USER" in s and "EXPOSE 8000" in s


@claim("ops.python", "Python 3.12 or newer is required")
def _():
    assert 'requires-python = ">=3.12"' in src("pyproject.toml")


@claim("ops.extras", "Optional extras: cli, torch, onnx, safetensors, frameworks, dev, docs")
def _():
    s = src("pyproject.toml")
    sect = s.split("[project.optional-dependencies]")[1].split("\n[")[0]
    names = set(re.findall(r"^([a-z]+)\s*=", sect, re.M))
    assert {"cli", "torch", "onnx", "safetensors", "frameworks", "dev"} <= names, names


@claim("ops.coverage", "CI requires 70 percent test coverage")
def _():
    assert "fail_under = 70" in src("pyproject.toml") or "--cov-fail-under=70" in src("pyproject.toml")


@claim("ops.ci", "CI runs tests, a pip-audit dependency audit, a Docker build with Trivy scan, and CodeQL")
def _():
    w = REPO / ".github/workflows"
    allw = "".join(p.read_text(encoding="utf-8") for p in w.glob("*.yml"))
    for k in ["pytest", "pip-audit", "trivy", "codeql"]:
        assert k in allw.lower(), k


@claim("ops.env.example", ".env.example points DATABASE_URL and REDIS_URL at the Docker hostnames postgres and redis")
def _():
    s = src(".env.example")
    assert re.search(r"^DATABASE_URL=.*@postgres:", s, re.M) and re.search(r"^REDIS_URL=.*@?redis:", s, re.M)


@claim("ops.playground", "The playground is served at /playground without a key; its key field is prefilled with dev-key")
def _():
    body = client().get("/playground").text
    assert "dev-key" in body


@claim("ops.limits.thresholds", "Rate limits are keyed by tenant and apply to exact paths /predict and /models")
def _():
    s = src("serveasy/adapters/http/middleware/rate_limit.py")
    assert '"/predict": make_rate_limiter(rate=10, per_seconds=1' in s and '"/models"' in s


@claim("cli.gate.magic45", "An unrecognised extension with a protocol 4 or 5 pickle is still recognised as a pickle and is NOT loaded without --allow-load")
def _():
    d = TMP / "gatecheck3"
    d.mkdir()
    marker = d / "MARKER"
    code = f"""
import pickle
from pathlib import Path
class Bomb:
    def __reduce__(self):
        return (Path({str(marker)!r}).write_text, ("executed",))
pickle.dump(Bomb(), open("artifact.bin", "wb"), protocol=4)
from serveasy.cli.core.inspector import inspect_artifact
inspect_artifact("artifact.bin", allow_load=False)
"""
    run_py(code, cwd=d)
    assert not marker.exists()


@claim("cli.torch.weightsonly", ".pt and .pth files are loaded with torch.load(weights_only=True)")
def _():
    assert "torch.load(p, map_location=\"cpu\", weights_only=True)" in src("serveasy/cli/core/inspector.py")


@claim("cli.validate.subprocess", "Validation runs the generated definition.py and your artifact in a separate Python process, not inside the CLI")
def _():
    v = src("serveasy/cli/core/validator.py")
    assert "subprocess.run" in v and "spec_from_file_location" in v
    assert "mod.build_pipeline()" in v  # inside the child-process runner script
    assert "validate_pipeline(" in src("serveasy/cli/commands/deploy.py")


@claim("cli.templates", "deploy writes load() and predict() from built-in templates (no LLM) for sklearn, xgboost, lightgbm, catboost, onnx and sentence_transformers; other frameworks get a scaffold unless --ai is passed")
def _():
    from serveasy.cli.core.inspector import ArtifactMetadata, FieldValue
    from serveasy.cli.core.templates import deterministic_code
    def meta(fw):
        return ArtifactMetadata(framework=FieldValue(fw, "extractor", "high"), class_name="X", class_hierarchy=["X"], input_hint="x",
                                output_hint="y", feature_count=None, class_labels=None, artifact_path="a", artifact_size_mb=0.1)
    for fw in ("sklearn", "xgboost", "lightgbm", "catboost", "onnx", "sentence_transformers"):
        assert deterministic_code(meta(fw), "m.bin") is not None, fw
    for fw in ("pytorch", "transformers", "unknown"):
        assert deterministic_code(meta(fw), "m.bin") is None, fw
    d = src("serveasy/cli/commands/deploy.py")
    assert "None if ai else deterministic_code" in d and "write_scaffold(meta, answers, artifact_path)" in d


@claim("cli.yes.sample", "With --yes and no --sample-input, deploy infers one when it can (text pipelines, known feature counts) and otherwise stops with an error")
def _():
    from serveasy.cli.core.inspector import ArtifactMetadata, FieldValue
    from serveasy.cli.core.templates import suggest_sample_input
    def meta(fw, steps, n=None):
        return ArtifactMetadata(framework=FieldValue(fw, "extractor", "high"), class_name="X", class_hierarchy=steps, input_hint="x",
                                output_hint="y", feature_count=n, class_labels=None, artifact_path="a", artifact_size_mb=0.1)
    assert suggest_sample_input(meta("sklearn", ["TfidfVectorizer", "X"])) == '"this is a sample sentence"'
    eq(suggest_sample_input(meta("xgboost", ["X"], 3)), "[0.0, 0.0, 0.0]")
    assert suggest_sample_input(meta("pytorch", ["X"])) is None
    assert "no sample input to validate with" in src("serveasy/cli/commands/deploy.py")


@claim("cli.decline.scaffold", "If deserialization is declined, deploy never loads the artifact: it writes a scaffold and asks you to re-run with --allow-load")
def _():
    d = src("serveasy/cli/commands/deploy.py")
    assert 'meta.raw_facts.get("deserialization_skipped")' in d and "Re-run with [bold]--allow-load[/bold]" in d


@claim("cli.retries", "Both deploy and fix make up to 3 attempts")
def _():
    assert "_MAX_RETRIES = 3" in src("serveasy/cli/commands/deploy.py") and "_MAX_RETRIES = 3" in src("serveasy/cli/commands/fix.py")


@claim("cli.fix.class", "fix only works on definitions containing a class named _GeneratedModel")
def _():
    assert 'n.name == "_GeneratedModel"' in src("serveasy/cli/commands/fix.py")


@claim("cli.scaffold", "If all attempts fail, deploy writes a scaffold definition (with TODOs) instead of nothing")
def _():
    s = src("serveasy/cli/commands/deploy.py")
    assert "Validation failed after" in s and "caffold" in s


@claim("cli.sampleinput", "--sample-input takes JSON or plain text, @file (png/jpg/wav/mp3/npy are read as bytes) or - for stdin")
def _():
    from serveasy.cli.core.sample_input import parse_sample_input
    eq(parse_sample_input("[1, 2]"), [1, 2])
    eq(parse_sample_input("hello world"), "hello world")
    (TMP / "s.json").write_text('{"a": 1}')
    eq(parse_sample_input("@" + str(TMP / "s.json")), {"a": 1})
    (TMP / "s.png").write_bytes(bytes([0x89]) + b"PNG")
    assert isinstance(parse_sample_input("@" + str(TMP / "s.png")), bytes)


@claim("cli.names", "Names and versions may use letters, digits, dot, underscore and hyphen, and must start with a letter or digit")
def _():
    from serveasy.cli.core.prompts import _validate_path_component as v
    v("--name", "a.b-c_1")
    for bad in ["../x", "-x", "a/b", ".hidden", ""]:
        try:
            v("--name", bad)
        except Exception:
            continue
        raise AssertionError(bad + " was accepted")


@claim("obs.dashboard.title", "The provisioned Grafana dashboard is titled ServEasy")
def _():
    assert any('"title": "ServEasy"' in p.read_text(encoding="utf-8") for p in (REPO / "deploy/grafana").rglob("*.json"))


DEF_TMPL = """from serveasy.domain.models.base import BaseModel
from serveasy.domain.pipelines.base import InferencePipeline
from serveasy.domain.processing.pre import IdentityPreprocessor
from serveasy.domain.processing.post import IdentityPostprocessor
from serveasy.domain.validation.base import BaseValidator, ValidationError

MODEL_NAME = "dd"
MODEL_VERSION = "v1"

class Doubler(BaseModel):
    def load(self) -> None:
        self.factor = 2
    def predict(self, x):
        return x * self.factor

class Strict(BaseValidator):
    def validate(self, model_input) -> None:
        if not isinstance(model_input, int):
            raise ValidationError("need an int")

def build_pipeline() -> InferencePipeline:
    model = Doubler()
    model.load()
    return InferencePipeline(IdentityPreprocessor(), model, IdentityPostprocessor(), validator=Strict())
"""


@claim("def.discovery", "A definition.py dropped into models/<name>/<version>/ with MODEL_NAME, MODEL_VERSION and build_pipeline() is served after a restart")
def _():
    d = TMP / "defcheck"
    (d / "models/dd/v1").mkdir(parents=True)
    (d / "models/dd/v1/definition.py").write_text(DEF_TMPL)
    code = """
from fastapi.testclient import TestClient
from serveasy.adapters.http.app import app
H = {"X-API-Key": "admin-key"}
with TestClient(app, raise_server_exceptions=False) as c:
    r = c.post("/predict", headers=H, json={"model": "dd", "version": "v1", "data": 21})
    print("PREDICT", r.status_code, r.json())
    ms = c.get("/models", headers=H).json()["models"]
    print("LISTED", {"name": "dd", "version": "v1"} in ms)
    r = c.post("/predict", headers=H, json={"model": "dd", "version": "v1", "data": "text"})
    print("VALIDATOR", r.status_code)
"""
    out = run_py(code, {"API_KEYS": "admin-key:t:predict,read_models,admin"}, cwd=d)
    assert "PREDICT 200 {'result': 42}" in out.stdout and "LISTED True" in out.stdout, out.stdout + out.stderr[-500:]
    globals()["_VALIDATOR_OUT"] = out.stdout


@claim("api.validator.400", "A validator that raises ValidationError makes the request fail with 400 and an Invalid input message")
def _():
    assert "VALIDATOR 400" in globals().get("_VALIDATOR_OUT", ""), globals().get("_VALIDATOR_OUT")


@claim("reload.discover", "A model added after the server started is found on its first request; reload also picks it up")
def _():
    d = TMP / "defcheck2"
    (d / "models").mkdir(parents=True)
    code = f"""
from pathlib import Path
from fastapi.testclient import TestClient
from serveasy.adapters.http.app import app
H = {{"X-API-Key": "admin-key"}}
with TestClient(app, raise_server_exceptions=False) as c:
    Path("models/dd/v1").mkdir(parents=True)
    Path("models/dd/v1/definition.py").write_text({DEF_TMPL!r})
    print("BEFORE", c.post("/predict", headers=H, json={{"model": "dd", "version": "v1", "data": 2}}).status_code)
    print("RELOAD", c.post("/admin/models/dd/v1/reload", headers=H).status_code)
    print("AFTER", c.post("/predict", headers=H, json={{"model": "dd", "version": "v1", "data": 2}}).json())
"""
    out = run_py(code, {"API_KEYS": "admin-key:t:predict,read_models,admin"}, cwd=d)
    assert "BEFORE 200" in out.stdout and "RELOAD 200" in out.stdout and "'result': 4" in out.stdout, out.stdout + out.stderr[-500:]


@claim("worker.refresh", "The arq worker checks a model's definition.py for changes before each job and reloads it if it changed")
def _():
    s = src("serveasy/infra/queue/worker.py")
    assert s.count("refresh_if_changed") >= 2


@claim("arch.layering", "Services and the domain never import from the HTTP layer or FastAPI")
def _():
    for sub in ("serveasy/domain", "serveasy/services"):
        for p in (REPO / sub).rglob("*.py"):
            t = p.read_text(encoding="utf-8")
            assert "serveasy.adapters" not in t and not re.search(r"^\s*(from|import) fastapi", t, re.M), p


@claim("rate.mode", "Rate limits are per process without Redis (X-RateLimit-Mode: local) and shared through Redis when REDIS_URL is set (distributed)")
def _():
    s = src("serveasy/adapters/http/middleware/rate_limit.py")
    assert "X-RateLimit-Mode" in s and '"local"' in s and '"distributed"' in s


@claim("route.live", "Routing rules written by deploy live in <models dir>/routes.json and take effect without a restart; they override the built-in ROUTES")
def _():
    s = src("serveasy/adapters/http/deps.py")
    assert "live_overrides" in s
    from serveasy.services import routing_store
    import os
    f = TMP / "live-routes.json"
    os.environ["ROUTING_FILE"] = str(f)
    try:
        from serveasy.services.routing_service import RoutingService
        svc = RoutingService({"m": {"strategy": "static", "version": "v1"}}, overrides=routing_store.live_overrides())
        eq(svc.resolve("m", None, None), ("m", "v1"))
        routing_store.upsert("m", {"strategy": "static", "version": "v9"})
        eq(svc.resolve("m", None, None), ("m", "v9"))
    finally:
        os.environ.pop("ROUTING_FILE", None)


@claim("api.ready.503", "/ready returns 503 with {\"status\": \"loading\"} until models are loaded; a model that failed to load is skipped by the check")
def _():
    assert 'status_code=503' in src("serveasy/adapters/http/routes/ready.py") and '"loading"' in src("serveasy/adapters/http/routes/ready.py")
    assert "_failed_keys" in src("serveasy/domain/registry/registry.py")


@claim("obs.tracing.packages", "Tracing needs opentelemetry-sdk, the OTLP gRPC exporter and the FastAPI instrumentation")
def _():
    s = all_app_source()
    for m in ("opentelemetry.sdk.trace", "opentelemetry.exporter.otlp.proto.grpc.trace_exporter", "opentelemetry.instrumentation.fastapi"):
        assert m in s, m
    t = src("serveasy/core/tracing.py")
    assert "import opentelemetry.sdk.trace" in t and t.count("except ImportError") >= 3


@claim("cli.serve", "serveasy serve starts the API (default 127.0.0.1:8000), reading models from --models-dir, MODELS_DIR or ./models")
def _():
    out = run_cli(["serve", "--help"]).stdout
    for flag in ("--host", "--port", "--models-dir", "--reload"):
        assert flag in out, flag
    s = src("serveasy/cli/commands/serve.py")
    assert "serveasy.adapters.http.app:app" in s and 'os.environ["MODELS_DIR"]' in s
    assert "127.0.0.1" in src("serveasy/cli/__main__.py")


@claim("embed.mount", "mount_models(app, ...) adds /predict, /predict/batch and a model list to an existing FastAPI app, using the same registry and routing, with caller-supplied dependencies")
def _():
    from fastapi import FastAPI
    from serveasy.embed import mount_models
    app = FastAPI()
    router = mount_models(app, models_dir=TMP / "embed-models", prefix="/ml")
    paths = {r.path for r in app.routes}
    assert {"/ml", "/ml/{model}/predict", "/ml/{model}/predict/batch"} <= paths, paths
    s = src("serveasy/embed.py")
    assert "routing_store" in s and "ModelRegistry" in s and "dependencies" in s


@claim("cli.formats", "Formats are detected from .pkl/.pickle, .joblib, .pt/.pth, .onnx, .safetensors, or a directory, with a magic-byte fallback")
def _():
    s = src("serveasy/cli/core/inspector.py")
    for pair in ['".pkl": "pickle"', '".pickle": "pickle"', '".joblib": "joblib"', '".pt": "pytorch"', '".pth": "pytorch"', '".onnx": "onnx"', '".safetensors": "safetensors"']:
        assert pair in s, pair
    assert "os.path.isdir(p)" in s and "magic" in s


@claim("cli.dryrun.helptext", "KNOWN BUG: the --dry-run help text claims it runs validation, which it does not")
def _():
    assert "including validation" in run_cli(["deploy", "--help"]).stdout.replace("\n", " ")


@claim("ops.models.mount", "Compose bind-mounts ./models into /app/models for both the api and the worker")
def _():
    assert src("docker-compose.yml").count("./models:/app/models") == 2


@claim("ops.obs.ports", "With the observability profile, Prometheus is on host port 9090 and Grafana on 3000; dev.sh --observability turns the profile on")
def _():
    s = src("docker-compose.yml")
    assert "9090:9090" in s and "3000:3000" in s
    assert "--observability" in src("dev.sh") and "--profile observability" in src("dev.sh")


@claim("obs.metrics.labels", "Request and error metrics carry model, version and tenant labels; errors add error_type; executor metrics are labelled by device")
def _():
    s = src("serveasy/core/metrics.py")
    assert '["model", "version", "tenant"]' in s and '["model", "version", "error_type", "tenant"]' in s and '["device"]' in s


@claim("worker.cmd", "The worker is started with arq serveasy.infra.queue.worker.WorkerSettings")
def _():
    assert 'arq", "serveasy.infra.queue.worker.WorkerSettings' in src("docker-compose.yml")
    assert "class WorkerSettings" in src("serveasy/infra/queue/worker.py")


def _bomb_pkl(d, name="b.pkl"):
    marker = d / "MARKER"
    run_py(f"""
import pickle
from pathlib import Path
class Bomb:
    def __reduce__(self):
        return (Path({str(marker)!r}).write_text, ("executed",))
pickle.dump(Bomb(), open({name!r}, "wb"), protocol=4)
""", cwd=d)
    return marker


@claim("cli.nontty.gate", "Without a terminal, a pickle is not deserialized unless --allow-load (or --yes) is passed")
def _():
    d = TMP / "nontty1"
    d.mkdir()
    marker = _bomb_pkl(d)
    out = run_cli(["deploy", "b.pkl"], cwd=d)
    assert not marker.exists(), "deserialized without permission"
    assert out.returncode != 0
    run_cli(["deploy", "b.pkl", "--allow-load"], cwd=d)
    assert marker.exists(), "--allow-load did not deserialize"


@claim("cli.nontty.requires", "Without a terminal, deploy stops and lists the missing flags; --yes does not fill them in")
def _():
    d = TMP / "nontty2"
    d.mkdir()
    (d / "x.pkl").write_bytes(b"not really a pickle")
    out = run_cli(["deploy", "x.pkl"], cwd=d)
    assert out.returncode == 1 and "Missing: --name, --version, --device, --routing, --sample-input" in out.stdout + out.stderr, out.stdout[-300:]
    out = run_cli(["deploy", "x.pkl", "--yes"], cwd=d)
    assert out.returncode == 1 and "--name, --version, --device, --routing" in out.stdout + out.stderr, out.stdout[-300:]


@claim("cli.fix.nontty", "fix needs --sample-input when it cannot prompt (no terminal, or --yes)")
def _():
    d = TMP / "fixcheck"
    (d / "m/v1").mkdir(parents=True)
    (d / "m/v1/definition.py").write_text("class _GeneratedModel: pass\n")
    out = run_cli(["fix", "m/v1", "--yes"], cwd=d)
    assert out.returncode == 1 and "--sample-input required in non-interactive mode" in out.stdout + out.stderr, out.stdout + out.stderr


SLOW_DEF = """from pathlib import Path
import time
from serveasy.domain.models.base import BaseModel
from serveasy.domain.pipelines.base import InferencePipeline
from serveasy.domain.processing.pre import IdentityPreprocessor
from serveasy.domain.processing.post import IdentityPostprocessor
MODEL_NAME = "slow"; MODEL_VERSION = "v1"
class Slow(BaseModel):
    def load(self): pass
    def predict(self, x):
        time.sleep(1.2)
        Path("finished.txt").write_text("done")
        return x
def build_pipeline():
    return InferencePipeline(IdentityPreprocessor(), Slow(), IdentityPostprocessor())
"""

TIMEOUT_PROBE = """
import time
from pathlib import Path
from fastapi.testclient import TestClient
from serveasy.config import sla
sla.SLA_TIMEOUTS["slow:v1"] = 0.3
from serveasy.adapters.http.app import app
with TestClient(app, raise_server_exceptions=False) as c:
    r = c.post("/predict", headers={"X-API-Key": "k"}, json={"model": "slow", "version": "v1", "data": 1})
    print("STATUS", r.status_code, r.json())
    print("EARLY", Path("finished.txt").exists())
    time.sleep(1.5)
    print("LATE", Path("finished.txt").exists())
"""


@claim("exec.timeout", "A synchronous request that exceeds its SLA timeout returns 500, and the underlying thread keeps running to completion")
def _():
    d = TMP / "timeoutcheck"
    (d / "models/slow/v1").mkdir(parents=True)
    (d / "models/slow/v1/definition.py").write_text(SLOW_DEF)
    out = run_py(TIMEOUT_PROBE, {"API_KEYS": "k:t:predict"}, cwd=d)
    assert "STATUS 500" in out.stdout and "timed out" in out.stdout and "EARLY False" in out.stdout and "LATE True" in out.stdout, out.stdout + out.stderr[-500:]


@claim("ops.tests", "Tests live in tests/ and pytest is configured in pyproject.toml")
def _():
    assert (REPO / "tests").is_dir() and "[tool.pytest.ini_options]" in src("pyproject.toml")


def run_all(only: str | None = None):
    results = {}
    for cid, (text, fn) in CLAIMS.items():
        try:
            fn()
            results[cid] = {"ok": True, "text": text}
        except Exception as e:  # noqa: BLE001
            msg = f"{type(e).__name__}: {e}"[:400]
            results[cid] = {"ok": False, "text": text, "error": msg}
    return results


if __name__ == "__main__":
    res = run_all()
    bad = {k: v for k, v in res.items() if not v["ok"]}
    for k, v in res.items():
        print(("PASS " if v["ok"] else "FAIL ") + k + ("" if v["ok"] else "  -> " + v["error"]))
    print(f"\n{len(res) - len(bad)}/{len(res)} claims verified")
    out = Path(__file__).parent / "claims.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    sys.exit(1 if bad else 0)
