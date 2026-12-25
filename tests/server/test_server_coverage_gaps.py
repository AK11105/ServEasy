"""Issue #95: server paths that had no test."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from serveasy.adapters.http.app import app


def test_debug_loaded_requires_admin_and_lists_models(monkeypatch):
    from serveasy.adapters.http import deps
    monkeypatch.setenv("DATABASE_URL", "")      # never the developer's real services
    monkeypatch.setenv("REDIS_URL", "")
    monkeypatch.setenv("SQLITE_DB_PATH", ":memory:")
    monkeypatch.setattr(deps, "_job_store", None)
    with TestClient(app, raise_server_exceptions=False) as c:
        assert c.get("/debug/models/loaded", headers={"X-API-Key": "dev-key"}).status_code == 403
        c.post("/predict", headers={"X-API-Key": "dev-key"}, json={"model": "echo", "version": "v1", "data": 1})
        r = c.get("/debug/models/loaded", headers={"X-API-Key": "admin-key"})
        assert r.status_code == 200
        assert {"name": "echo", "version": "v1"} in r.json()["loaded_models"]


def test_onnx_executor_runs_times_out_and_ignores_a_closed_pool():
    pytest.importorskip("onnxruntime")
    import time

    from serveasy.execution.executor import ExecutionTimeoutError
    from serveasy.execution.onnx_executor import OnnxExecutor

    ex = OnnxExecutor(max_workers=1)
    assert ex.submit(lambda x: x + 1, 1) == 2
    with pytest.raises(ExecutionTimeoutError):
        ex.submit(lambda: time.sleep(0.5), timeout_s=0.05)
    ex._executor.shutdown(wait=True)
    ex.submit_background(lambda: None)   # a closed pool must not raise
