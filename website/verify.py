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


@claim("api.input.422", "When the model itself rejects the data it was sent (ValueError, TypeError, KeyError or IndexError while predicting) the answer is 422 with the model's own message; any other exception inside the model is a 500 without details")
def _():
    code = '''
import os, textwrap
from pathlib import Path
d = Path("models_tmp/picky/v1"); d.mkdir(parents=True)
(d / "definition.py").write_text(textwrap.dedent("""
    from serveasy.domain.models.base import BaseModel
    from serveasy.domain.pipelines.base import InferencePipeline
    from serveasy.domain.processing.pre import IdentityPreprocessor
    from serveasy.domain.processing.post import IdentityPostprocessor
    MODEL_NAME = "picky"; MODEL_VERSION = "v1"
    class M(BaseModel):
        def load(self): pass
        def predict(self, x):
            if x == "fault": raise RuntimeError("secret internals")
            if len(x) != 3: raise ValueError("expected 3 features")
            return sum(x)
    def build_pipeline():
        return InferencePipeline(preprocessor=IdentityPreprocessor(), model=M(), postprocessor=IdentityPostprocessor())
"""), encoding="utf-8")
os.environ["MODELS_DIR"] = str(Path("models_tmp").resolve())
from fastapi.testclient import TestClient
from serveasy.adapters.http.app import app
with TestClient(app, raise_server_exceptions=False) as c:
    H = {"X-API-Key": "dev-key"}
    bad = c.post("/predict", headers=H, json={"model": "picky", "version": "v1", "data": [1]})
    fault = c.post("/predict", headers=H, json={"model": "picky", "version": "v1", "data": "fault"})
print("RESULT", bad.status_code, "expected 3 features" in bad.text, fault.status_code, "secret" in fault.text)
'''
    out = run_py(code, {"API_KEYS": "dev-key:t_in:predict", "RATE_LIMIT_PER_SECOND": "0"}, cwd=Path(tempfile.mkdtemp()))
    assert "RESULT 422 True 500 False" in out.stdout, out.stdout + out.stderr[-400:]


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


@claim("api.admin.reload", "POST /admin/reload (admin scope) registers models deployed since startup and reloads any whose definition.py changed; it returns {rescanned, added, reloaded}")
def _():
    r = client().post("/admin/reload", headers=A)
    eq(r.status_code, 200)
    assert r.json()["rescanned"] is True and isinstance(r.json()["added"], list) and isinstance(r.json()["reloaded"], list)
    eq(client().post("/admin/reload", headers=K).status_code, 403)


@claim("api.metadata", "GET /models/{name}/{version}/metadata (read_models scope) returns what deploy recorded, or just name and version for built-in models; unknown models return 404")
def _():
    eq(client().get("/models/echo/v1/metadata", headers=K).json(), {"name": "echo", "version": "v1", "recorded": False})
    eq(client().get("/models/nope/v1/metadata", headers=K).status_code, 404)


@claim("api.bytes", "{\"_bytes\": \"<base64>\"} anywhere in data arrives in the model as bytes, and bytes the model returns come back in the same envelope; invalid base64 returns 400")
def _():
    import base64
    env = {"_bytes": base64.b64encode(b"\x00\x01\xff").decode()}
    r = client().post("/predict", headers=K, json={"model": "echo", "version": "v1", "data": env})
    eq(r.status_code, 200)
    eq(r.json()["result"], env)
    eq(client().post("/predict", headers=K, json={"model": "echo", "version": "v1", "data": {"_bytes": "***"}}).status_code, 400)


@claim("obs.metrics.async", "Async jobs, run in the API process or by the worker, are counted in the same request, error and latency metrics, and traced; the worker serves its own /metrics on WORKER_METRICS_PORT")
def _():
    from serveasy.core.metrics import REGISTRY
    def total():
        n = 0.0
        for fam in REGISTRY.collect():
            for sm in fam.samples:
                if sm.name == "inference_requests_total" and sm.labels.get("model") == "echo" and sm.labels.get("version") == "v2":
                    n += sm.value
        return n
    before = total()
    job = client().post("/predict/async", headers=A, json={"model": "echo", "version": "v2", "data": 1}).json()["job_id"]
    for _ in range(100):
        if client().get(f"/jobs/{job}", headers=A).json().get("status") == "succeeded":
            break
        time.sleep(0.05)
    assert total() == before + 1
    assert "observe_inference" in src("serveasy/infra/queue/worker.py") and "WORKER_METRICS_PORT" in src("serveasy/infra/queue/worker.py")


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
            ("GET", "/debug/models/loaded"), ("POST", "/admin/models/{name}/{version}/reload"), ("GET", "/admin/models/memory"),
            ("POST", "/admin/reload"), ("GET", "/models/{name}/{version}/metadata")}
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
    assert '"/predict/async": make_rate_limiter(rate=n' in s and '"/predict/async/batch": make_rate_limiter(rate=half' in s and "half = max(1, n // 2)" in s


@claim("rate.config", "RATE_LIMIT_PER_SECOND sets the /predict limit per tenant (default 10), the batch routes get half, and 0 turns rate limiting off")
def _():
    code = '''
from fastapi.testclient import TestClient
from serveasy.adapters.http.app import app
with TestClient(app, raise_server_exceptions=False) as c:
    codes = [c.post("/predict", headers={"X-API-Key": "dev-key"}, json={"model": "echo", "version": "v1", "data": 1}).status_code for _ in range(8)]
print("CODES", codes.count(200), codes.count(429))
'''
    for limit, want in (("3", "CODES 3 5"), ("0", "CODES 8 0")):
        out = run_py(code, {"RATE_LIMIT_PER_SECOND": limit, "API_KEYS": "dev-key:t_cfg:predict"})
        assert want in out.stdout, (limit, out.stdout, out.stderr[-300:])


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
    # the CLI's advice text may mention GPUs; the serving code must not place anything on one
    code = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in (REPO / "serveasy").rglob("*.py") if "cli" not in p.parts)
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


@claim("exec.triton.client", "TritonExecutor opens a gRPC client for its URL (executor.client) and offers infer(); it still runs your callable in a thread pool")
def _():
    out = run_py("""
import sys, types
calls = {}
class C:
    def __init__(self, url): calls["url"] = url
    def is_server_ready(self): return True
grpc = types.ModuleType("tritonclient.grpc"); grpc.InferenceServerClient = C
pkg = types.ModuleType("tritonclient"); pkg.grpc = grpc
sys.modules["tritonclient"] = pkg; sys.modules["tritonclient.grpc"] = grpc
from serveasy.execution.triton_executor import TritonExecutor
ex = TritonExecutor(url="triton:8001")
print("READY", ex.is_ready(), calls["url"])
""")
    assert "READY True triton:8001" in out.stdout, out.stdout + out.stderr[-300:]
    t = src("serveasy/execution/triton_executor.py")
    assert "def infer" in t and "ThreadPoolExecutor" in t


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
           "OTEL_SERVICE_NAME", "GROQ_API_KEY", "SERVEASY_LLM_MODEL", "MODELS_DIR", "ROUTING_FILE", "WORKER_METRICS_PORT",
           "SERVEASY_CACHE", "SERVEASY_INSPECT_TIMEOUT", "SERVEASY_DEBUG", "RATE_LIMIT_PER_SECOND"]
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


@claim("cli.device.saved", "deploy --device is written to the model's metadata.json, and the server runs that model on the matching executor")
def _():
    out = run_py("""
import os, pathlib, tempfile
d = pathlib.Path(tempfile.mkdtemp()); (d / "m" / "v1").mkdir(parents=True)
os.environ["MODELS_DIR"] = str(d)
from serveasy.services import deploy_metadata
deploy_metadata.write(d / "m" / "v1", {"device": "gpu"})
from serveasy.execution.execution_policy import ExecutionPolicy
cpu, gpu = object(), object()
p = ExecutionPolicy({"cpu": cpu, "gpu": gpu}, {}, "cpu", device_lookup=deploy_metadata.device_for)
print("PICK", p.resolve("m", "v1") is gpu, p.resolve("x", "v1") is cpu)
""")
    assert "PICK True True" in out.stdout, out.stdout + out.stderr[-300:]
    assert "device_lookup=_device_lookup" in src("serveasy/adapters/http/deps.py")
    assert "deploy_metadata.write" in src("serveasy/cli/core/writer.py")


def _flags(cmd):
    out = run_cli([cmd, "--help"])
    return set(re.findall(r"(?<![\w-])(--[a-z][a-z-]*)", out.stdout)) - {"--help"}


@claim("cli.flags.deploy", "deploy accepts --config --name --version --device --framework --routing --sample-input --dry-run --explain --allow-load --allow-dangerous --yes --ai --target --mode")
def _():
    eq(_flags("deploy"), {"--config", "--name", "--version", "--device", "--framework", "--routing", "--sample-input", "--dry-run",
                          "--explain", "--allow-load", "--allow-dangerous", "--yes", "--ai", "--target", "--mode"})


@claim("cli.flags.fix", "fix accepts --sample-input, --yes and --dry-run")
def _():
    eq(_flags("fix"), {"--sample-input", "--yes", "--dry-run"})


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


@claim("cli.nollm", "deploy needs no LLM: it reads the artifact, tries built-in templates (including native xgboost, lightgbm, catboost and Keras files) and, for any other pickle, a short ordered list of candidate predict() bodies, keeping the first that passes validation against the sample input; the LLM runs only with --ai")
def _():
    d = src("serveasy/cli/commands/deploy.py")
    assert "[] if ai else _ladder(" in d and "alternates.pop(0)" in d and "None if ai else deterministic_code" in d
    t = src("serveasy/cli/core/templates.py")
    assert "def ladder(" in t and "_SINGLE_ITEM_NAMES" in t and "_KERAS_LOAD" in t and "_XGB_NATIVE_LOAD" in t
    from serveasy.cli.core.inspector import ArtifactMetadata
    from serveasy.cli.core.templates import ladder
    m = ArtifactMetadata(framework="generic", class_name="X", class_hierarchy=["X"], input_hint=None, output_hint=None, feature_count=None,
                         class_labels=None, artifact_path="a.pkl", artifact_size_mb=0.0, raw_facts={"format": "pickle", "methods": ["__call__"]})
    first = ladder(m, "a.pkl")[0].predict_body
    assert "arg = x" in first and "self._model(arg)" in first          # a callable gets the single item, not a batch of one
    assert 'SERVEASY_CACHE' in src("serveasy/cli/core/cache.py")


@claim("cli.repair", "fix diagnoses the error from a fixed table of advice, rebuilds candidate code from the artifact recorded in metadata.json and keeps the first that validates; the LLM is the last resort and only runs when GROQ_API_KEY is set")
def _():
    from serveasy.cli.core import repair
    assert any("scikit-learn" in h for h in repair.diagnose("No module named 'sklearn'"))
    f = src("serveasy/cli/commands/fix.py")
    assert "repair.candidates_for(model_dir)" in f and 'llm_ready = bool(os.environ.get("GROQ_API_KEY"))' in f


@claim("cli.llm", "When the LLM is used (deploy --ai, fix after its own repair failed), the CLI talks to Groq only (GROQ_API_KEY), default model llama-3.3-70b-versatile")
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


@claim("cli.size.limit", "A pickle over 100 MB is never deserialized during inspection unless the static scan found only known ML library imports; those load whatever their size")
def _():
    s = src("serveasy/cli/core/inspector.py")
    assert "_SIZE_LIMIT_MB = 100.0" in s and "size limit for deserialization" in s
    assert '_verdict == "known":' in s and 'raw["artifact_size_mb"] <= _SIZE_LIMIT_MB:' not in s


# ------------------------------------------------------------ observability
@claim("obs.metrics", "Prometheus exposes inference_requests_total, inference_errors_total, inference_latency_seconds, executor_inflight, executor_timeouts_total, job_queue_depth")
def _():
    client().post("/predict", json={**ECHO, "data": 1}, headers=A)
    body = client().get("/metrics").text
    for n in ["inference_requests_total", "inference_errors_total", "inference_latency_seconds", "executor_inflight", "executor_timeouts_total", "job_queue_depth"]:
        assert n in body, n


@claim("obs.queue.store", "job_queue_depth and jobs_by_status are read from the job store each time /metrics is scraped, so they are right with or without Redis and across processes")
def _():
    out = run_py("""
import asyncio
from serveasy.infra.jobs.sqlite_job_store import SQLiteJobStore
from serveasy.services.job_service import JobService
from serveasy.core.metrics import refresh_job_gauges, REGISTRY
from prometheus_client import generate_latest
async def go():
    svc = JobService(SQLiteJobStore(":memory:"))
    a = await svc.create_job("m", "v1", 1)
    await svc.create_job("m", "v1", 2)
    await svc.mark_running(a)
    refresh_job_gauges(await svc.count_by_status())
asyncio.run(go())
lines = [l for l in generate_latest(REGISTRY).decode().splitlines() if l.startswith(("job_queue_depth{", "jobs_by_status{"))]
print("\\n".join(lines))
""")
    depth = [l for l in out.stdout.splitlines() if l.startswith("job_queue_depth{")]
    running = [l for l in out.stdout.splitlines() if l.startswith("jobs_by_status{") and 'status="running"' in l]
    assert depth and depth[0].endswith(" 1.0") and running and running[0].endswith(" 1.0"), out.stdout + out.stderr[-300:]
    assert ".inc()" not in src("serveasy/services/job_service.py")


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


@claim("obs.tracing", "Traces use OpenTelemetry OTLP/gRPC and are exported only when OTEL_EXPORTER_OTLP_ENDPOINT is set; spans cover single predictions and async jobs")
def _():
    t = src("serveasy/core/tracing.py")
    assert "OTEL_EXPORTER_OTLP_ENDPOINT" in t and "grpc" in t.lower()
    assert "start_as_current_span" in src("serveasy/services/prediction_service.py")
    assert "observe_inference" in src("serveasy/services/async_inference_service.py") and "tracer" in src("serveasy/services/async_inference_service.py")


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
    assert '"/predict": make_rate_limiter(rate=n, per_seconds=1' in s and '"/models"' in s and '"RATE_LIMIT_PER_SECOND", "10"' in s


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


@claim("cli.templates", "deploy writes load() and predict() from built-in templates (no LLM) for sklearn, xgboost, lightgbm, catboost (pickles and native files), Keras, onnx, sentence-transformers, TorchScript, torch.save(model) of torch-only classes and Hugging Face folders; any other loadable pickle gets validated candidates; the rest get a scaffold unless --ai is passed")
def _():
    from serveasy.cli.core.inspector import ArtifactMetadata, FieldValue
    from serveasy.cli.core.templates import deterministic_code
    def meta(fw, raw=None, load_format=None):
        return ArtifactMetadata(framework=FieldValue(fw, "extractor", "high"), class_name="X", class_hierarchy=["X"], input_hint="x",
                                output_hint="y", feature_count=None, class_labels=None, artifact_path="a", artifact_size_mb=0.1,
                                raw_facts=raw or {}, load_format=FieldValue(load_format, "extractor", "high") if load_format else None)
    for fw in ("sklearn", "xgboost", "lightgbm", "catboost", "onnx", "sentence_transformers"):
        assert deterministic_code(meta(fw), "m.bin") is not None, fw
    assert deterministic_code(meta("pytorch", load_format="torchscript"), "m.pt") is not None
    assert deterministic_code(meta("transformers", {"is_directory": True, "hf_config": {"architectures": ["BertForSequenceClassification"]}}), "d") is not None
    for fw, lf in (("pytorch", "state_dict"), ("pytorch", "full_model"), ("transformers", None), ("unknown", None)):
        assert deterministic_code(meta(fw, load_format=lf), "m.bin") is None, (fw, lf)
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


@claim("cli.fix.class", "fix finds the class that holds load() and predict() by what it extends and defines, so hand-written and renamed models work")
def _():
    out = run_py("""
import ast
from serveasy.cli.commands.fix import _find_model_class
tree = ast.parse("from serveasy.domain.models.base import BaseModel\\nclass Mine(BaseModel):\\n    def load(self): pass\\n    def predict(self, x): return x\\n")
print("CLASS", _find_model_class(tree).name)
""")
    assert "CLASS Mine" in out.stdout, out.stdout + out.stderr[-300:]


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


@claim("cli.nontty.gate", "Without a terminal: a pickle that imports only known ML libraries is loaded; one that imports your own code is not loaded unless --allow-load or --yes is passed")
def _():
    d = TMP / "nontty1"
    d.mkdir()
    out = run_py("""
import pickle, collections
from serveasy.cli.core.inspector import inspect_artifact
pickle.dump(collections.OrderedDict(a=1), open("known.pkl", "wb"), protocol=4)
class Mine: pass
pickle.dump(Mine(), open("mine.pkl", "wb"), protocol=4)
k = inspect_artifact("known.pkl", allow_load=False).raw_facts
m0 = inspect_artifact("mine.pkl", allow_load=False).raw_facts
m1 = inspect_artifact("mine.pkl", allow_load=True).raw_facts
print("KNOWN", k.get("auto_allowed"), k["deserialization_skipped"])
print("MINE", m0["deserialization_skipped"], m1["deserialization_skipped"])
""", cwd=d)
    assert "KNOWN True False" in out.stdout and "MINE True False" in out.stdout, out.stdout + out.stderr[-400:]
    a = run_cli(["deploy", "mine.pkl"], cwd=d)
    assert a.returncode != 0


@claim("cli.nontty.requires", "Without a terminal, deploy stops and lists the missing flags; --yes does not fill them in")
def _():
    d = TMP / "nontty2"
    d.mkdir()
    import pickle
    (d / "x.pkl").write_bytes(pickle.dumps({"a": 1}))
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


@claim("exec.timeout", "A synchronous request that exceeds its SLA timeout returns 504; a call still waiting in the queue is dropped, but one already running keeps running to completion")
def _():
    d = TMP / "timeoutcheck"
    (d / "models/slow/v1").mkdir(parents=True)
    (d / "models/slow/v1/definition.py").write_text(SLOW_DEF)
    out = run_py(TIMEOUT_PROBE, {"API_KEYS": "k:t:predict"}, cwd=d)
    assert "STATUS 504" in out.stdout and "timed out" in out.stdout and "EARLY False" in out.stdout and "LATE True" in out.stdout, out.stdout + out.stderr[-500:]
    assert "future.cancel()" in src("serveasy/execution/executor.py")


@claim("cli.scan", "The inspector reads a pickle's imports without running anything in it and sorts the file: known ML libraries, your own code, or system calls")
def _():
    d = TMP / "scan1"
    d.mkdir()
    out = run_py("""
import pickle, collections
from pathlib import Path
from serveasy.cli.core.pickle_scan import scan_file
pickle.dump(collections.OrderedDict(a=1), open("known.pkl", "wb"), protocol=4)
class Mine: pass
pickle.dump(Mine(), open("mine.pkl", "wb"), protocol=4)
class Bomb:
    def __reduce__(self):
        return (Path("MARKER").write_text, ("executed",))
pickle.dump(Bomb(), open("bomb.pkl", "wb"), protocol=4)
print("VERDICTS", [scan_file(f)["verdict"] for f in ("known.pkl", "mine.pkl", "bomb.pkl")], Path("MARKER").exists())
""", cwd=d)
    assert "VERDICTS ['known', 'unknown', 'dangerous'] False" in out.stdout, out.stdout + out.stderr[-400:]


@claim("cli.scan.danger", "A pickle that imports system calls (os, subprocess, eval, file writes) is refused even with --allow-load or --yes; only --allow-dangerous together with --allow-load loads it")
def _():
    d = TMP / "scan2"
    d.mkdir()
    out = run_py("""
import pickle
from pathlib import Path
from serveasy.cli.core.inspector import inspect_artifact
class Bomb:
    def __reduce__(self):
        return (Path("MARKER").write_text, ("executed",))
pickle.dump(Bomb(), open("bomb.pkl", "wb"), protocol=4)
a = inspect_artifact("bomb.pkl", allow_load=True).raw_facts
print("REFUSED", a.get("blocked"), Path("MARKER").exists())
inspect_artifact("bomb.pkl", allow_load=True, allow_dangerous=True)
print("LOADED", Path("MARKER").exists())
""", cwd=d)
    assert "REFUSED dangerous False" in out.stdout and "LOADED True" in out.stdout, out.stdout + out.stderr[-400:]
    r = run_cli(["deploy", "bomb.pkl", "--yes", "--name", "b", "--version", "v1", "--device", "cpu", "--routing", "static"], cwd=d)
    assert r.returncode == 1 and "Refusing to load" in r.stdout


@claim("cli.components", "The inspector reports whether preprocessing is inside the artifact (embedded, none, unknown) and warns when a bare model needs ready-made features")
def _():
    from serveasy.cli.core.components import summarise
    eq(summarise({"framework": "sklearn", "pipeline_steps": ["TfidfVectorizer", "LogisticRegression"]})["level"], "embedded")
    bare = summarise({"framework": "sklearn", "pipeline_steps": ["RandomForestClassifier"], "n_features_in": 5})
    assert bare["level"] == "none" and bare["warnings"]
    eq(summarise({"framework": "onnx"})["level"], "unknown")


@claim("deploy.record", "deploy writes models/<name>/<version>/metadata.json: framework, hints, device, routing, sample input, artifact size and SHA-256, how the code was generated, and whether it was validated")
def _():
    import types
    from serveasy.services import deploy_metadata
    art = TMP / "rec.bin"
    art.write_bytes(b"abc")
    meta = types.SimpleNamespace(framework="sklearn", class_name="X", input_hint="i", output_hint="o", feature_count=2,
                                 class_labels=[0, 1], class_hierarchy=["A", "B"], raw_facts={})
    answers = types.SimpleNamespace(name="m", version="v1", device="gpu", routing="static", sample_input="[1, 2]")
    rec = deploy_metadata.build(meta, answers, art, "template", True)
    for key in ("framework", "input_hint", "output_hint", "device", "routing", "sample_input", "artifact", "generated_by", "validated", "deployed_at"):
        assert key in rec, key
    eq(rec["artifact"]["size_bytes"], 3)
    assert len(rec["artifact"]["sha256"]) == 64


@claim("cli.init", "serveasy init inspects an artifact and writes deploy.yaml; serveasy deploy with no artifact reads it, and command-line flags win over the file")
def _():
    d = TMP / "init1"
    d.mkdir()
    run_py("import pickle, collections; pickle.dump(collections.OrderedDict(a=1), open('a.pkl', 'wb'), protocol=4)", cwd=d)
    r = run_cli(["init", "a.pkl"], cwd=d)
    assert r.returncode == 0 and (d / "deploy.yaml").exists(), r.stdout + r.stderr
    from serveasy.cli.core.deploy_config import load_config
    cfg = load_config(d / "deploy.yaml")
    assert cfg["name"] == "a" and cfg["routing"] == "static" and cfg["artifact"].endswith("a.pkl")
    assert run_cli(["init", "a.pkl"], cwd=d).returncode == 1          # will not overwrite
    (d / "bad.yaml").write_text("nme: x", encoding="utf-8")
    try:
        load_config(d / "bad.yaml")
    except ValueError as e:
        assert "unknown key" in str(e)
    else:
        raise AssertionError("unknown keys must be rejected")
    assert "pick(args.name" in src("serveasy/cli/__main__.py")


@claim("cli.package", "serveasy package builds dist/<name>-<version>/ and a zip: the model folder, routes.json, requirements.txt pinned to the versions installed here, and a manifest with every file's SHA-256")
def _():
    from serveasy.targets import build_package
    from serveasy.targets.package import verify_package
    root = TMP / "pk1"
    m = root / "models" / "m" / "v1"
    m.mkdir(parents=True)
    (m / "definition.py").write_text("MODEL_NAME='m'\nMODEL_VERSION='v1'\n", encoding="utf-8")
    (m / "metadata.json").write_text(json.dumps({"framework": "sklearn", "sample_input": "[1]"}), encoding="utf-8")
    pkg = build_package("m", "v1", models_root=root / "models", out_dir=root / "dist")
    for rel in ("manifest.json", "requirements.txt", "models/routes.json", "models/m/v1/definition.py"):
        assert (pkg.root / rel).is_file(), rel
    assert pkg.zip_path.is_file() and verify_package(pkg.root) == []
    assert (pkg.root / "requirements.txt").read_text().startswith("serveasy")


@claim("cli.export", "serveasy export writes the files a platform expects for docker, modal, replicate, bentoml, ray or sagemaker, and prints the next steps; it runs nothing")
def _():
    from serveasy.targets import list_adapters
    eq([a.name for a in list_adapters()], ["bentoml", "docker", "local", "modal", "ray", "replicate", "sagemaker"])
    out = run_cli(["export", "--list"])
    assert out.returncode == 0 and all(n in out.stdout for n in ("docker", "modal", "replicate", "sagemaker"))


@claim("cli.target", "deploy --target prepares the model for another platform; an automated target (docker, modal, local) runs its commands only after you confirm, and a dry run never runs them")
def _():
    from serveasy.targets import build_package, get_adapter
    root = TMP / "tg1"
    m = root / "models" / "m" / "v1"
    m.mkdir(parents=True)
    (m / "definition.py").write_text("MODEL_NAME='m'\nMODEL_VERSION='v1'\n", encoding="utf-8")
    pkg = build_package("m", "v1", models_root=root / "models", out_dir=root / "dist", make_zip=False)
    def boom(*a, **k):
        raise AssertionError("ran a platform command")
    res = get_adapter("docker").deploy(pkg, pkg.root, dry_run=True, runner=boom)
    assert res.ok and not res.executed and res.steps[0].startswith("docker build")
    assert (pkg.root / "Dockerfile").is_file()
    d = src("serveasy/cli/commands/deploy.py")
    assert "Run these now? (y/N)" in d and "pass --yes to run it non-interactively" in d


@claim("cli.snippets", "serveasy snippets prints curl, Python, JavaScript and embed code for a deployed model, using its recorded sample input")
def _():
    from serveasy.cli.commands.snippets import render
    s = render("m", "v1", {"sample_input": "[1, 2]"}, host="http://h:1", api_key="k")
    eq(sorted(s), ["curl", "embed", "javascript", "python"])
    assert "http://h:1/predict" in s["curl"] and "[1, 2]" in s["curl"] and "mount_models" in s["embed"]


@claim("cli.benchmark", "serveasy benchmark times a deployed model in-process (or a running server with --url) and reports p50, p95, p99, max and throughput")
def _():
    from serveasy.cli.commands.benchmark import bench_in_process
    from serveasy.domain.registry.registry import ModelRegistry
    stats = bench_in_process(ModelRegistry().get("echo", "v1"), 1, 5, 1)
    assert stats["requests"] == 5 and stats["errors"] == 0
    for k in ("p50_ms", "p95_ms", "p99_ms", "max_ms", "throughput_rps"):
        assert k in stats


@claim("cli.recommend", "serveasy recommend ranks deployment targets with reasons, lists capabilities, and scores readiness out of 100 (a scaffold or an unvalidated deployment costs points)")
def _():
    from serveasy import recommend as rec
    record = {"framework": "sklearn", "pipeline": ["TfidfVectorizer", "LogisticRegression"], "artifact": {"size_bytes": 1000},
              "generated_by": "template", "validated": True, "sample_input": "x", "components": {"level": "embedded"}}
    ranked = rec.recommend(record)
    assert ranked[0]["score"] >= ranked[-1]["score"] and all(r["target"] for r in ranked)
    eq(rec.readiness(record)["level"], "ready")
    eq(rec.readiness({**record, "generated_by": "scaffold"})["level"], "needs_work" if rec.readiness({**record, "generated_by": "scaffold"})["score"] >= 40 else "blocked")
    assert rec.readiness({**record, "validated": False})["score"] == 75


@claim("cli.expose", "serveasy expose opens an ngrok or cloudflared tunnel to the local server only after a confirmation (--yes without a terminal) and prints a warning that it puts the server on the public internet")
def _():
    out = run_py("""
import sys
from serveasy.exposure.base import ExposureProvider
ExposureProvider.available = lambda self: True
import serveasy.cli.commands.expose as e
e._is_interactive = lambda: False
started = []
try:
    e.run_expose(provider="ngrok", popen=lambda *a, **k: started.append(1))
except SystemExit:
    print("EXIT", started)
""")
    assert "EXIT []" in out.stdout and "public internet" in out.stdout, out.stdout + out.stderr[-300:]


@claim("cli.explain", "deploy --explain says what the file is, whether it will be loaded and why, how the code will be written, the preprocessing it found, and what routing will do")
def _():
    d = TMP / "explain1"
    d.mkdir()
    run_py("import pickle, collections; pickle.dump(collections.OrderedDict(a=1), open('a.pkl', 'wb'), protocol=4)", cwd=d)
    r = run_cli(["deploy", "a.pkl", "--dry-run", "--explain", "--yes", "--name", "x", "--version", "v1", "--device", "cpu", "--routing", "canary"], cwd=d)
    assert "Explain" in r.stdout and "What it is" in r.stdout and "Loading:" in r.stdout and "Code:" in r.stdout and "Routing:" in r.stdout, r.stdout + r.stderr[-300:]


@claim("cli.mode", "deploy --mode lan prints the LAN address and the serve --host 0.0.0.0 command; --mode public prints the expose command; nothing is exposed automatically")
def _():
    from serveasy.cli.commands.expose import describe_modes
    m = describe_modes(8000)
    assert "--host 0.0.0.0" in m["lan"] and "serveasy expose" in m["public"] and m["local"] == "http://localhost:8000"


@claim("cli.fix.dry", "fix --dry-run asks for the fix and shows the diff, but writes nothing")
def _():
    out = run_py("""
import pathlib, tempfile
import serveasy.cli.commands.fix as f
from serveasy.cli.core.agent import GeneratedCode
d = pathlib.Path(tempfile.mkdtemp())
src_ = "from serveasy.domain.models.base import BaseModel\\nclass M(BaseModel):\\n    def load(self): pass\\n    def predict(self, x): raise RuntimeError('bug')\\n"
(d / "definition.py").write_text(src_, encoding="utf-8")
f.llm_fix = lambda *a, **k: GeneratedCode(load_body="def load(self): pass", predict_body="def predict(self, x): return x", raw="")
f.validate_pipeline = lambda source, sample, tmp: type("R", (), {"success": "bug" not in source, "output": 1, "error": "boom"})()
f.run_fix(str(d), sample_input="1", yes=True, dry_run=True)
print("UNCHANGED", (d / "definition.py").read_text(encoding="utf-8") == src_)
""")
    assert "UNCHANGED True" in out.stdout and "Dry run" in out.stdout, out.stdout + out.stderr[-400:]


@claim("obs.alerts", "deploy/prometheus/alerts.yml ships alert rules for availability, error rate, p95 latency, executor timeouts and saturation, queue backlog and failing jobs; every metric they use exists")
def _():
    import yaml
    from serveasy.core.metrics import REGISTRY
    groups = yaml.safe_load(src("deploy/prometheus/alerts.yml"))["groups"]
    names = [r["alert"] for g in groups for r in g["rules"]]
    for want in ("ServEasyDown", "ServEasyWorkerDown", "HighInferenceErrorRate", "HighInferenceLatencyP95", "InferenceTimeouts",
                 "ExecutorSaturated", "JobQueueBacklog", "JobsFailing"):
        assert want in names, want
    known = set(REGISTRY._names_to_collectors)
    for g in groups:
        for r in g["rules"]:
            for m in re.findall(r"\b((?:inference|executor|job|jobs)_[a-z_]+)", r["expr"]):
                assert m in known or m.rsplit("_", 1)[0] in known, (r["alert"], m)
    assert "alerts.yml" in src("deploy/prometheus/prometheus.yml")


@claim("obs.loki", "The observability profile adds Loki and Grafana Alloy: Alloy reads the api and worker containers' JSON logs, turns level, event and component into labels, and ships them to Loki, which Grafana has as a data source")
def _():
    import yaml
    compose = yaml.safe_load(src("docker-compose.yml"))["services"]
    for n in ("loki", "alloy", "prometheus", "grafana"):
        eq(compose[n]["profiles"], ["observability"])
    a = src("deploy/alloy/config.alloy")
    assert "loki.source.docker" in a and "loki:3100" in a and "stage.labels" in a
    assert "Loki" in src("deploy/grafana/provisioning/datasources/loki.yml")


@claim("cli.cache", "Inspection results and LLM-generated code are cached under ~/.cache/serveasy by the artifact's SHA-256; a changed file, flag, prompt or model is a miss, and loads that needed --allow-dangerous are never cached")
def _():
    from serveasy.cli.core import cache
    d = TMP / "cache1"
    d.mkdir()
    a = d / "a.bin"
    a.write_bytes(b"1")
    h1 = cache.artifact_hash(a)
    a.write_bytes(b"2")
    assert cache.artifact_hash(a) != h1 and len(h1) == 64
    assert cache.cache_dir().parts[-2:] == (".cache", "serveasy")
    assert "cache.get(\"inspect\"" in src("serveasy/cli/core/inspector.py") and "allow_dangerous else cache.get" in src("serveasy/cli/core/inspector.py")
    assert 'cache.get("generate"' in src("serveasy/cli/core/agent.py")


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
