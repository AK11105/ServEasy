"""What deploying and serving a hundred real models turned up (see tests/cli/test_cli_no_llm.py for the CLI half)."""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from conftest import ROOT

_MODEL = '''
from serveasy.domain.models.base import BaseModel
from serveasy.domain.pipelines.base import InferencePipeline
from serveasy.domain.processing.pre import IdentityPreprocessor
from serveasy.domain.processing.post import IdentityPostprocessor
MODEL_NAME = "picky"
MODEL_VERSION = "v1"
class _M(BaseModel):
    def load(self): pass
    def predict(self, x):
        if not isinstance(x, list) or len(x) != 3:
            raise ValueError("expected 3 features, got " + repr(x)[:40])
        if x[0] == "boom":
            raise RuntimeError("a real fault inside the model")
        return sum(x)
def build_pipeline():
    m = _M(); m.load()
    return InferencePipeline(preprocessor=IdentityPreprocessor(), model=m, postprocessor=IdentityPostprocessor())
'''

_BROKEN = '''
MODEL_NAME = "broken"
MODEL_VERSION = "v1"
def build_pipeline():
    return len(5)          # a TypeError of ours, nothing to do with what the caller sent
'''


@pytest.fixture()
def client(tmp_path, monkeypatch):
    d = tmp_path / "models" / "picky" / "v1"
    d.mkdir(parents=True)
    (d / "definition.py").write_text(textwrap.dedent(_MODEL), encoding="utf-8")
    for k, v in {"MODELS_DIR": str(tmp_path / "models"), "DATABASE_URL": "", "REDIS_URL": "", "SQLITE_DB_PATH": ":memory:"}.items():
        monkeypatch.setenv(k, v)
    from serveasy.adapters.http import deps
    monkeypatch.setattr(deps, "_job_store", None)
    from serveasy.adapters.http.app import app
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


H = {"X-API-Key": "dev-key"}


def test_input_the_model_rejects_is_a_422_with_the_models_own_message(client):
    r = client.post("/predict", headers=H, json={"model": "picky", "version": "v1", "data": [1, 2]})
    assert r.status_code == 422
    assert "ValueError" in r.json()["detail"] and "expected 3 features" in r.json()["detail"]
    assert "Traceback" not in r.text


def test_a_real_fault_in_the_model_is_still_a_500_without_details(client):
    r = client.post("/predict", headers=H, json={"model": "picky", "version": "v1", "data": ["boom", 1, 2]})
    assert r.status_code == 500 and "real fault" not in r.text


def test_a_broken_definition_is_never_blamed_on_the_caller(client, tmp_path):
    d = tmp_path / "models" / "broken" / "v1"
    d.mkdir(parents=True)
    (d / "definition.py").write_text(textwrap.dedent(_BROKEN), encoding="utf-8")
    client.post("/admin/reload", headers={"X-API-Key": "admin-key"}, json={})
    r = client.post("/predict", headers=H, json={"model": "broken", "version": "v1", "data": [1, 2, 3]})
    assert r.status_code != 422, r.text


def test_the_batch_route_makes_the_same_distinction(client):
    r = client.post("/predict/batch", headers=H, json={"model": "picky", "version": "v1", "items": [[1, 2, 3], [1]]})
    assert r.status_code == 422 and "expected 3 features" in r.json()["detail"]
    ok = client.post("/predict/batch", headers=H, json={"model": "picky", "version": "v1", "items": [[1, 2, 3], [4, 5, 6]]})
    assert ok.status_code == 200 and ok.json()["results"] == [6, 15]


def test_bad_input_counts_as_invalid_input_not_as_an_inference_error(client):
    client.post("/predict", headers=H, json={"model": "picky", "version": "v1", "data": [1]})
    client.post("/predict", headers=H, json={"model": "picky", "version": "v1", "data": ["boom", 1, 2]})
    metrics = client.get("/metrics", headers=H).text
    assert 'reason="invalid_input"' in metrics or "invalid_input" in metrics
    assert "inference_error" in metrics


def test_the_job_store_keeps_one_connection(tmp_path):
    """Opening a new SQLite connection per write cost ~25 ms each on Windows, three per /predict."""
    from serveasy.infra.jobs.sqlite_job_store import SQLiteJobStore
    store = SQLiteJobStore(str(tmp_path / "jobs.db"))
    first = store._connect()
    assert store._connect() is first and store._connect() is first


def test_the_rate_limit_is_configurable_and_can_be_switched_off():
    code = textwrap.dedent('''
        from fastapi.testclient import TestClient
        from serveasy.adapters.http.app import app
        with TestClient(app, raise_server_exceptions=False) as c:
            codes = [c.post("/predict", headers={"X-API-Key": "dev-key"}, json={"model": "echo", "version": "v1", "data": 1}).status_code for _ in range(8)]
        print("CODES", codes.count(200), codes.count(429))
    ''')
    base = dict(os.environ)
    base.update({"PYTHONPATH": str(ROOT), "DATABASE_URL": "", "REDIS_URL": "", "SQLITE_DB_PATH": ":memory:", "LOG_LEVEL": "CRITICAL",
                 "API_KEYS": "dev-key:t_cfg:predict", "ENV": "development"})
    for limit, want in (("3", "CODES 3 5"), ("0", "CODES 8 0")):
        out = subprocess.run([sys.executable, "-c", code], env={**base, "RATE_LIMIT_PER_SECOND": limit}, capture_output=True, text=True, timeout=120)
        assert want in out.stdout, (limit, out.stdout, out.stderr[-300:])
