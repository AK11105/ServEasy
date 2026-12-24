"""HTTP status codes, tenant isolation and async routing."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from serveasy.adapters.http.app import app

DEV = {"X-API-Key": "dev-key"}
ADMIN = {"X-API-Key": "admin-key"}


@pytest.fixture(scope="module")
def client():
    # In-memory SQLite, no Redis: independent of whatever the developer's .env points at.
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


def test_missing_scope_is_403_not_500(client, monkeypatch):
    from serveasy.security import auth
    from serveasy.security.auth import Identity
    monkeypatch.setitem(auth.API_KEYS, "ro", Identity("ro", "t_ro", {"read_models"}))
    r = client.post("/predict", json={"model": "echo", "version": "v1", "data": 1}, headers={"X-API-Key": "ro"})
    assert r.status_code == 403
    assert "Missing Scope" in r.json()["detail"]


def test_unroutable_model_without_version_is_400(client):
    r = client.post("/predict", json={"model": "ghost", "data": 1}, headers=DEV)
    assert r.status_code == 400


def test_async_without_version_uses_routing(client):
    r = client.post("/predict/async", json={"model": "echo", "data": 1}, headers=DEV)
    assert r.status_code == 200
    assert client.post("/predict/async", json={"model": "ghost", "data": 1}, headers=DEV).status_code == 400
    assert client.post("/predict/async/batch", json={"model": "ghost", "items": [1]}, headers=DEV).status_code == 400


def test_unknown_job_is_404(client):
    r = client.get("/jobs/00000000-0000-0000-0000-000000000000", headers=DEV)
    assert r.status_code == 404


def test_jobs_are_private_to_their_tenant(client, monkeypatch):
    from serveasy.security import auth
    from serveasy.security.auth import Identity
    monkeypatch.setitem(auth.API_KEYS, "other", Identity("other", "t_other", {"predict"}))
    job = client.post("/predict/async", json={"model": "echo", "version": "v1", "data": 1}, headers=DEV).json()["job_id"]
    assert client.get(f"/jobs/{job}", headers=DEV).status_code == 200
    assert client.get(f"/jobs/{job}", headers={"X-API-Key": "other"}).status_code == 404
    assert client.get(f"/predict/async/{job}", headers={"X-API-Key": "other"}).status_code == 404
    assert client.get(f"/jobs/{job}", headers=ADMIN).status_code == 200


def test_sqlite_store_migrates_existing_db_without_losing_jobs(tmp_path):
    import sqlite3
    from serveasy.infra.jobs.sqlite_job_store import SQLiteJobStore
    db = tmp_path / "jobs.db"
    c = sqlite3.connect(db)
    c.executescript("""
        CREATE TABLE jobs (id TEXT PRIMARY KEY, model_name TEXT NOT NULL, model_version TEXT NOT NULL,
          payload TEXT NOT NULL, status TEXT NOT NULL, device TEXT NOT NULL, created_at TEXT NOT NULL,
          started_at TEXT, finished_at TEXT, result TEXT, error_type TEXT, error_message TEXT);
        CREATE TABLE schema_version (version INTEGER NOT NULL);
        INSERT INTO schema_version VALUES (1);
        INSERT INTO jobs VALUES ('11111111-1111-1111-1111-111111111111','m','v1','1','succeeded','cpu',
          '2026-01-01T00:00:00+00:00',NULL,NULL,'2',NULL,NULL);
    """)
    c.commit(); c.close()
    store = SQLiteJobStore(str(db))
    import asyncio
    from uuid import UUID
    job = asyncio.run(store.get(UUID("11111111-1111-1111-1111-111111111111")))
    assert job.model_name == "m" and job.tenant_id is None
