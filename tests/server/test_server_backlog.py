"""504 on timeout, job gauges, async metrics, admin rescan, model metadata, bytes envelope, Triton, device."""
from __future__ import annotations

import base64
import json
import sys
import threading
import time
import types

import pytest
from fastapi.testclient import TestClient

from serveasy.adapters.http.app import app

DEV = {"X-API-Key": "dev-key"}
ADMIN = {"X-API-Key": "admin-key"}


@pytest.fixture(scope="module")
def client():
    import os
    from serveasy.adapters.http import deps
    saved = {k: os.environ.get(k) for k in ("DATABASE_URL", "REDIS_URL", "SQLITE_DB_PATH")}
    os.environ.update({"DATABASE_URL": "", "REDIS_URL": "", "SQLITE_DB_PATH": ":memory:"})
    deps._job_store = None
    try:
        with TestClient(app, raise_server_exceptions=False) as c:
            yield c
    finally:
        deps._job_store = None
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ---- timeouts are 504, and a queued call that timed out never runs -----------------------------

def _make_executors_time_out(monkeypatch):
    from serveasy.adapters.http import deps
    from serveasy.execution.executor import ExecutionTimeoutError

    def boom(*a, **k):
        raise ExecutionTimeoutError("Inference execution timed out")

    for ex in deps.get_execution_policy()._executors.values():
        monkeypatch.setattr(ex, "submit", boom)
        monkeypatch.setattr(ex, "submit_batch", boom)


def test_sync_timeout_is_504(client, monkeypatch):
    _make_executors_time_out(monkeypatch)
    r = client.post("/predict", json={"model": "echo", "version": "v1", "data": 1}, headers=DEV)
    assert r.status_code == 504
    assert "timed out" in r.json()["detail"]


def test_batch_timeout_is_504(client, monkeypatch):
    _make_executors_time_out(monkeypatch)
    r = client.post("/predict/batch", json={"model": "echo", "version": "v1", "items": [1, 2]}, headers=DEV)
    assert r.status_code == 504


def test_timed_out_call_waiting_in_the_queue_is_dropped():
    from serveasy.execution.executor import ExecutionTimeoutError, InferenceExecutor
    ex = InferenceExecutor(device="cpu", max_workers=1)
    gate, ran = threading.Event(), []
    ex._executor.submit(gate.wait)                 # occupy the only worker
    with pytest.raises(ExecutionTimeoutError):
        ex.submit(lambda: ran.append(1), timeout_s=0.05)
    gate.set()
    time.sleep(0.2)
    assert ran == []


# ---- job gauges come from the store -------------------------------------------------------------

def test_refresh_job_gauges_sets_and_clears():
    from serveasy.core import metrics
    metrics.refresh_job_gauges({("m", "v1", "pending"): 3, ("m", "v1", "succeeded"): 5})
    assert metrics.JOB_QUEUE_DEPTH.labels("m", "v1")._value.get() == 3
    assert metrics.JOBS_BY_STATUS.labels("m", "v1", "succeeded")._value.get() == 5
    metrics.refresh_job_gauges({("m", "v1", "succeeded"): 5})
    assert metrics.JOB_QUEUE_DEPTH.labels("m", "v1")._value.get() == 0


def test_sqlite_store_counts_by_status():
    import asyncio
    from serveasy.infra.jobs.sqlite_job_store import SQLiteJobStore
    from serveasy.services.job_service import JobService

    async def go():
        svc = JobService(SQLiteJobStore(":memory:"))
        a = await svc.create_job("m", "v1", 1)
        await svc.create_job("m", "v1", 2)
        await svc.mark_running(a)
        return await svc.count_by_status()

    counts = asyncio.run(go())
    assert counts[("m", "v1", "pending")] == 1
    assert counts[("m", "v1", "running")] == 1


def test_metrics_endpoint_reports_pending_jobs_and_async_inference(client):
    from serveasy.adapters.http import deps
    before = _sample("inference_requests_total", model="echo", version="v2")
    r = client.post("/predict/async", json={"model": "echo", "version": "v2", "data": 1}, headers=DEV)
    assert r.status_code == 200
    for _ in range(50):
        if client.get(f"/jobs/{r.json()['job_id']}", headers=DEV).json().get("status") == "succeeded":
            break
        time.sleep(0.05)
    text = client.get("/metrics").text
    assert "jobs_by_status" in text and "job_queue_depth" in text
    assert _sample("inference_requests_total", model="echo", version="v2") > before


def _sample(name, **labels):
    from serveasy.core.metrics import REGISTRY
    total = 0.0
    for fam in REGISTRY.collect():
        for s in fam.samples:
            if s.name == name and all(s.labels.get(k) == v for k, v in labels.items()):
                total += s.value
    return total


def test_observe_inference_counts_errors_and_reraises():
    from serveasy.core.metrics import observe_inference
    before = _sample("inference_errors_total", model="mm", version="v9", error_type="KeyError")
    with pytest.raises(KeyError):
        with observe_inference("mm", "v9", "t"):
            raise KeyError("x")
    assert _sample("inference_errors_total", model="mm", version="v9", error_type="KeyError") == before + 1


# ---- POST /admin/reload ---------------------------------------------------------------------------

def test_admin_reload_requires_admin_and_rescans(client, tmp_path, monkeypatch):
    from serveasy.adapters.http import deps
    assert client.post("/admin/reload", headers=DEV).status_code == 403

    registry = deps.get_registry()
    monkeypatch.setattr(registry, "_models_dir", tmp_path)
    d = tmp_path / "late" / "v1"
    d.mkdir(parents=True)
    (d / "definition.py").write_text(_ECHO_DEFINITION.format(name="late", version="v1"), encoding="utf-8")

    r = client.post("/admin/reload", headers=ADMIN)
    assert r.status_code == 200
    assert "late:v1" in r.json()["added"]

    (d / "definition.py").write_text(_ECHO_DEFINITION.format(name="late", version="v1") + "\n# edited\n", encoding="utf-8")
    import os
    os.utime(d / "definition.py", (time.time() + 5, time.time() + 5))
    assert "late:v1" in client.post("/admin/reload", headers=ADMIN).json()["reloaded"]


_ECHO_DEFINITION = '''
from serveasy.domain.models.base import BaseModel
from serveasy.domain.processing.pre import IdentityPreprocessor
from serveasy.domain.processing.post import IdentityPostprocessor
from serveasy.domain.pipelines.base import InferencePipeline

MODEL_NAME = {name!r}
MODEL_VERSION = {version!r}

class _M(BaseModel):
    def load(self): pass
    def predict(self, x): return x

def build_pipeline():
    m = _M(); m.load()
    return InferencePipeline(IdentityPreprocessor(), m, IdentityPostprocessor())
'''


# ---- GET /models/{name}/{version}/metadata --------------------------------------------------------

def test_metadata_for_builtin_unknown_and_recorded(client, tmp_path, monkeypatch):
    from serveasy.adapters.http import deps
    assert client.get("/models/echo/v1/metadata", headers=DEV).json() == {"name": "echo", "version": "v1", "recorded": False}
    assert client.get("/models/ghost/v1/metadata", headers=DEV).status_code == 404

    registry = deps.get_registry()
    monkeypatch.setattr(registry, "_models_dir", tmp_path)
    d = tmp_path / "rec" / "v1"
    d.mkdir(parents=True)
    (d / "definition.py").write_text(_ECHO_DEFINITION.format(name="rec", version="v1"), encoding="utf-8")
    (d / "metadata.json").write_text(json.dumps({"name": "rec", "version": "v1", "framework": "sklearn"}), encoding="utf-8")
    body = client.get("/models/rec/v1/metadata", headers=DEV).json()
    assert body["recorded"] is True and body["framework"] == "sklearn"


def test_metadata_needs_read_models_scope(client, monkeypatch):
    from serveasy.security import auth
    from serveasy.security.auth import Identity
    monkeypatch.setitem(auth.API_KEYS, "nope", Identity("nope", "t", {"predict"}))
    assert client.get("/models/echo/v1/metadata", headers={"X-API-Key": "nope"}).status_code == 403


# ---- {"_bytes": base64} envelope ---------------------------------------------------------------------

def test_bytes_envelope_round_trip_through_the_api(client):
    raw = bytes(range(256))
    env = {"_bytes": base64.b64encode(raw).decode()}
    r = client.post("/predict", json={"model": "echo", "version": "v1", "data": env}, headers=DEV)
    assert r.status_code == 200
    assert r.json()["result"] == env


def test_bad_base64_is_400(client):
    r = client.post("/predict", json={"model": "echo", "version": "v1", "data": {"_bytes": "***not base64***"}}, headers=DEV)
    assert r.status_code == 400
    assert "base64" in r.json()["detail"]


def test_bytes_envelope_unit():
    from serveasy.core.binary import decode_bytes, encode_bytes
    nested = {"image": {"_bytes": base64.b64encode(b"abc").decode()}, "tags": [{"_bytes": ""}], "other": {"_bytes": "x", "k": 1}}
    out = decode_bytes(nested)
    assert out["image"] == b"abc" and out["tags"] == [b""]
    assert out["other"] == {"_bytes": "x", "k": 1}        # extra keys: not an envelope
    assert decode_bytes(encode_bytes({"a": [b"zz", 1]})) == {"a": [b"zz", 1]}


# ---- Triton executor uses its URL ----------------------------------------------------------------------

def _fake_triton(monkeypatch):
    calls = {}

    class Client:
        def __init__(self, url):
            calls["url"] = url

        def is_server_ready(self):
            return True

        def infer(self, model_name, inputs, outputs, model_version, client_timeout):
            calls["infer"] = (model_name, [i.name for i in inputs], model_version)

            class Res:
                def as_numpy(self, n):
                    return [1, 2, 3]

                def get_response(self):
                    return types.SimpleNamespace(outputs=[types.SimpleNamespace(name="out")])
            return Res()

    class InferInput:
        def __init__(self, name, shape, dtype):
            self.name, self.shape, self.dtype = name, shape, dtype

        def set_data_from_numpy(self, a):
            self.data = a

    class Requested:
        def __init__(self, name):
            self.name = name

    grpc = types.ModuleType("tritonclient.grpc")
    grpc.InferenceServerClient, grpc.InferInput, grpc.InferRequestedOutput = Client, InferInput, Requested
    pkg = types.ModuleType("tritonclient")
    pkg.grpc = grpc
    monkeypatch.setitem(sys.modules, "tritonclient", pkg)
    monkeypatch.setitem(sys.modules, "tritonclient.grpc", grpc)
    return calls


def test_triton_executor_connects_to_its_url_and_infers(monkeypatch):
    calls = _fake_triton(monkeypatch)
    from serveasy.execution.triton_executor import TritonExecutor
    import numpy as np
    ex = TritonExecutor(url="triton.internal:8001")
    assert ex.is_ready() is True and calls["url"] == "triton.internal:8001"
    out = ex.infer("resnet", {"input": np.zeros((1, 3), dtype="float32")}, model_version="2")
    assert out == {"out": [1, 2, 3]}
    assert calls["infer"] == ("resnet", ["input"], "2")


def test_triton_dtype_mapping():
    from serveasy.execution.triton_executor import _triton_dtype
    assert _triton_dtype("float32") == "FP32"
    with pytest.raises(ValueError):
        _triton_dtype("complex64")


# ---- deploy --device is remembered ---------------------------------------------------------------------

def test_device_chosen_at_deploy_selects_the_executor(tmp_path, monkeypatch):
    from serveasy.execution.execution_policy import ExecutionPolicy
    from serveasy.services import deploy_metadata
    monkeypatch.setenv("MODELS_DIR", str(tmp_path))
    (tmp_path / "m" / "v1").mkdir(parents=True)
    deploy_metadata.write(tmp_path / "m" / "v1", {"device": "gpu"})
    cpu, gpu = object(), object()
    policy = ExecutionPolicy({"cpu": cpu, "gpu": gpu}, {}, "cpu", device_lookup=deploy_metadata.device_for)
    assert policy.resolve("m", "v1") is gpu
    assert policy.resolve("other", "v1") is cpu
    # the static table still wins
    policy2 = ExecutionPolicy({"cpu": cpu, "gpu": gpu}, {"m:v1": "cpu"}, "cpu", device_lookup=deploy_metadata.device_for)
    assert policy2.resolve("m", "v1") is cpu
