"""mount_models: serve deployed models from inside someone else's FastAPI app."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.testclient import TestClient

from serveasy.embed import mount_models

DEF = '''
from serveasy.domain.models.base import BaseModel
from serveasy.domain.processing.pre import IdentityPreprocessor
from serveasy.domain.processing.post import IdentityPostprocessor
from serveasy.domain.pipelines.base import InferencePipeline
MODEL_NAME = "dbl"
MODEL_VERSION = "v1"
class _M(BaseModel):
    def load(self): pass
    def predict(self, x): return x * 2
def build_pipeline():
    m = _M(); m.load()
    return InferencePipeline(IdentityPreprocessor(), m, IdentityPostprocessor())
'''


@pytest.fixture
def models(tmp_path, monkeypatch):
    d = tmp_path / "models" / "dbl" / "v1"
    d.mkdir(parents=True)
    (d / "definition.py").write_text(DEF, encoding="utf-8")
    monkeypatch.setenv("ROUTING_FILE", str(tmp_path / "models" / "routes.json"))
    return tmp_path / "models"


def test_predict_batch_list_and_routing(models):
    (models / "routes.json").write_text(json.dumps({"dbl": {"strategy": "static", "version": "v1"}}))
    app = FastAPI()
    mount_models(app, models_dir=models, prefix="/ml")
    c = TestClient(app)
    assert c.post("/ml/dbl/predict", json={"data": 21}).json() == {"result": 42, "model": "dbl", "version": "v1"}
    assert c.post("/ml/dbl/predict/batch", json={"items": [1, 2]}).json()["results"] == [2, 4]
    assert {"name": "dbl", "version": "v1"} in c.get("/ml").json()["models"]


def test_explicit_version_unknown_model_and_missing_rule(models):
    app = FastAPI()
    mount_models(app, models_dir=models)
    c = TestClient(app)
    assert c.post("/ml/dbl/predict", json={"data": 2, "version": "v1"}).status_code == 200
    assert c.post("/ml/dbl/predict", json={"data": 2}).status_code == 400   # no routing rule
    assert c.post("/ml/ghost/predict", json={"data": 2, "version": "v1"}).status_code == 404


def test_host_dependencies_protect_the_routes(models):
    def require_key(x_token: str = Header(default="")):
        if x_token != "secret":
            raise HTTPException(status_code=401)

    app = FastAPI()
    mount_models(app, models_dir=models, dependencies=[Depends(require_key)])
    c = TestClient(app)
    assert c.get("/ml").status_code == 401
    assert c.get("/ml", headers={"X-Token": "secret"}).status_code == 200


def test_a_model_deployed_after_mounting_is_found(models, tmp_path):
    app = FastAPI()
    other = tmp_path / "later"
    mount_models(app, models_dir=other)
    c = TestClient(app)
    assert c.post("/ml/dbl/predict", json={"data": 1, "version": "v1"}).status_code == 404
    d = other / "dbl" / "v1"
    d.mkdir(parents=True)
    (d / "definition.py").write_text(DEF, encoding="utf-8")
    assert c.post("/ml/dbl/predict", json={"data": 1, "version": "v1"}).json()["result"] == 2
