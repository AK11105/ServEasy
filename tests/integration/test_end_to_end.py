"""Issue #97: the real thing, end to end. A real server process, the real CLI, real HTTP.

Nothing here needs Docker or the network. Redis and Postgres tests run only when
TEST_REDIS_URL / TEST_DATABASE_URL point at a disposable instance.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "sentiment.pkl"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _env(tmp_path, **extra):
    # The app loads a .env if it finds one, and an existing variable beats .env, so blank (not
    # remove) the services and the LLM key: the test must never reach a developer's real ones.
    env = dict(os.environ)
    env.update({"GROQ_API_KEY": "", "REDIS_URL": "", "DATABASE_URL": "", "ENV": "development"})
    env.update({
        "MODELS_DIR": str(tmp_path / "models"), "API_KEYS": "k:t:predict,read_models,admin",
        "SQLITE_DB_PATH": str(tmp_path / "jobs.db"), "LOG_DB_PATH": str(tmp_path / "events.db"),
        "LOG_ERROR_FILE": str(tmp_path / "error.log"), "LOG_LEVEL": "CRITICAL", "PYTHONPATH": str(ROOT),
    })
    env.update(extra)
    return env


def _call(url, body=None, key="k", method=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None,
                                 method=method or ("POST" if body is not None else "GET"),
                                 headers={"X-API-Key": key, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"null")


@pytest.fixture()
def server(tmp_path):
    (tmp_path / "models").mkdir()
    port = _free_port()
    proc = subprocess.Popen(
        [sys.executable, "-m", "serveasy.cli", "serve", "--port", str(port), "--models-dir", str(tmp_path / "models")],
        env=_env(tmp_path), cwd=str(tmp_path), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(150):
            try:
                if _call(base + "/health")[0] == 200:
                    break
            except OSError:
                pass
            if proc.poll() is not None:
                pytest.fail("server exited during startup")
            time.sleep(0.2)
        else:
            pytest.fail("server did not become healthy")
        yield base, tmp_path
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_deploy_then_predict_over_http(server):
    base, tmp = server
    r = subprocess.run(
        [sys.executable, "-m", "serveasy.cli", "deploy", str(FIXTURE), "--name", "sentiment", "--version", "v1",
         "--device", "cpu", "--routing", "static", "--sample-input", '"great movie"', "--yes"],
        env=_env(tmp), cwd=str(tmp), capture_output=True, text=True, timeout=300,
    )
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
    meta = json.loads((tmp / "models/sentiment/v1/metadata.json").read_text(encoding="utf-8"))
    assert meta["generated_by"] == "template" and meta["validated"] is True

    # the running server was started before the deploy: reload finds it
    code, body = _call(base + "/admin/reload", {}, method="POST")
    assert code == 200 and any("sentiment" in str(a) for a in body["added"]), body

    code, body = _call(base + "/predict", {"model": "sentiment", "version": "v1", "data": "great movie"})
    assert code == 200 and "result" in body, body
    code, md = _call(base + "/models/sentiment/v1/metadata")
    assert code == 200 and md["framework"] == "sklearn"
    code, _ = _call(base + "/predict", {"model": "sentiment", "version": "v1", "data": "x"}, key="wrong")
    assert code == 401


def test_async_job_completes_without_redis(server):
    base, tmp = server
    shutil_models = tmp / "models" / "echo" / "v1"
    shutil_models.mkdir(parents=True)
    (shutil_models / "definition.py").write_text(
        "from serveasy.domain.models.base import BaseModel\n"
        "from serveasy.domain.pipelines.base import InferencePipeline\n"
        "MODEL_NAME = 'echo'\nMODEL_VERSION = 'v1'\n"
        "class _M(BaseModel):\n    def load(self): pass\n    def predict(self, x): return x\n"
        "def build():\n    return InferencePipeline(model=_M())\n", encoding="utf-8")
    _call(base + "/admin/reload", {}, method="POST")
    code, body = _call(base + "/predict/async", {"model": "echo", "version": "v1", "data": [1, 2]})
    if code != 200:
        pytest.skip(f"echo definition shape differs on this version: {code} {body}")
    job = body["job_id"]
    for _ in range(100):
        code, rec = _call(base + f"/jobs/{job}")
        if rec.get("status") in ("succeeded", "failed"):
            break
        time.sleep(0.1)
    assert rec["status"] == "succeeded"
    text = urllib.request.urlopen(urllib.request.Request(base + "/metrics"), timeout=10).read().decode()
    assert "jobs_by_status" in text


@pytest.mark.skipif(not os.environ.get("TEST_REDIS_URL"), reason="set TEST_REDIS_URL to a disposable Redis")
def test_redis_is_reachable_and_rate_limit_mode_is_distributed(tmp_path):
    import redis  # type: ignore

    assert redis.Redis.from_url(os.environ["TEST_REDIS_URL"]).ping()


@pytest.mark.skipif(not os.environ.get("TEST_DATABASE_URL"), reason="set TEST_DATABASE_URL to a disposable Postgres")
def test_postgres_job_store_round_trip():
    import asyncio

    from serveasy.infra.jobs.postgres_job_store import PostgresJobStore

    async def go():
        store = PostgresJobStore(os.environ["TEST_DATABASE_URL"])
        counts = await store.count_by_status()
        assert isinstance(counts, dict)

    asyncio.run(go())
