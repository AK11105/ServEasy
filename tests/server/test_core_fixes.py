"""Regression tests for the behaviours fixed after the July 2026 freeze."""
from __future__ import annotations

import json
import random
import textwrap
import time

import pytest

from serveasy.cli.core.prompts import _next_version
from serveasy.domain.registry.registry import ModelNotFoundError, ModelRegistry
from serveasy.services import routing_store
from serveasy.services.routing_service import RoutingService


# --- auto-versioning is numeric -------------------------------------------------------

def test_next_version_after_v9_is_v10(tmp_path):
    for n in range(1, 10):
        (tmp_path / "m" / f"v{n}").mkdir(parents=True)
    assert _next_version("m", str(tmp_path)) == "v10"


def test_next_version_after_v10_is_v11_not_v10(tmp_path):
    for n in (1, 2, 9, 10):
        (tmp_path / "m" / f"v{n}").mkdir(parents=True)
    assert _next_version("m", str(tmp_path)) == "v11"


def test_next_version_ignores_non_version_dirs(tmp_path):
    (tmp_path / "m" / "v2").mkdir(parents=True)
    (tmp_path / "m" / "scratch").mkdir()
    assert _next_version("m", str(tmp_path)) == "v3"


# --- registry: models dir, reload from disk, discovery after startup -------------------

DEFINITION = textwrap.dedent('''
    from serveasy.domain.models.base import BaseModel
    from serveasy.domain.processing.pre import IdentityPreprocessor
    from serveasy.domain.processing.post import IdentityPostprocessor
    from serveasy.domain.pipelines.base import InferencePipeline

    MODEL_NAME = "demo"
    MODEL_VERSION = "v1"

    class _M(BaseModel):
        def load(self): pass
        def predict(self, x): return {reply!r}

    def build_pipeline():
        m = _M(); m.load()
        return InferencePipeline(IdentityPreprocessor(), m, IdentityPostprocessor())
''')


def _write(models, reply):
    d = models / "demo" / "v1"
    d.mkdir(parents=True, exist_ok=True)
    (d / "definition.py").write_text(DEFINITION.format(reply=reply), encoding="utf-8")


def test_models_dir_comes_from_environment(tmp_path, monkeypatch):
    _write(tmp_path, "one")
    monkeypatch.setenv("MODELS_DIR", str(tmp_path))
    assert ("demo", "v1") in ModelRegistry().list_models()


def test_reload_picks_up_edited_code(tmp_path):
    _write(tmp_path, "one")
    reg = ModelRegistry(models_dir=tmp_path)
    assert reg.get("demo", "v1").run("x") == "one"
    _write(tmp_path, "two")
    reg.reload("demo", "v1")
    assert reg.get("demo", "v1").run("x") == "two"


def test_model_deployed_after_startup_is_found_without_restart(tmp_path):
    reg = ModelRegistry(models_dir=tmp_path)
    with pytest.raises(ModelNotFoundError):
        reg.get("demo", "v1")
    _write(tmp_path, "late")
    assert reg.get("demo", "v1").run("x") == "late"


def test_refresh_if_changed_reloads_only_when_file_changes(tmp_path):
    _write(tmp_path, "one")
    reg = ModelRegistry(models_dir=tmp_path)
    reg.get("demo", "v1")
    assert reg.refresh_if_changed("demo", "v1") is False
    time.sleep(0.05)
    _write(tmp_path, "two")
    import os
    p = tmp_path / "demo" / "v1" / "definition.py"
    os.utime(p, (time.time() + 5, time.time() + 5))
    assert reg.refresh_if_changed("demo", "v1") is True
    assert reg.get("demo", "v1").run("x") == "two"


# --- routing --------------------------------------------------------------------------

def test_canary_percent_is_exact():
    random.seed(1234)
    svc = RoutingService({"m": {"strategy": "canary", "primary": "v1", "canary": "v2", "canary_percent": 10}})
    n = 20000
    hits = sum(svc.resolve("m", None, None)[1] == "v2" for _ in range(n))
    assert abs(hits / n - 0.10) < 0.01


def test_canary_100_percent_always_canary():
    svc = RoutingService({"m": {"strategy": "canary", "primary": "v1", "canary": "v2", "canary_percent": 100}})
    assert all(svc.resolve("m", None, None)[1] == "v2" for _ in range(200))


def test_build_entry_canary_splits_against_previous_version():
    entry, note = routing_store.build_entry("v2", "canary", {"strategy": "static", "version": "v1"})
    assert note is None
    assert entry == {"strategy": "canary", "primary": "v1", "canary": "v2", "canary_percent": 10}


def test_build_entry_canary_with_no_previous_falls_back_to_static_with_note():
    entry, note = routing_store.build_entry("v1", "canary", None)
    assert entry == {"strategy": "static", "version": "v1"}
    assert "static" in note


def test_build_entry_ab_splits_fifty_fifty():
    entry, _ = routing_store.build_entry("v2", "ab", {"strategy": "static", "version": "v1"})
    assert entry == {"strategy": "ab", "variants": {"v1": 50, "v2": 50}}


def test_routes_file_overrides_builtin_and_reloads_on_change(tmp_path, monkeypatch):
    f = tmp_path / "routes.json"
    monkeypatch.setenv("ROUTING_FILE", str(f))
    svc = RoutingService({"m": {"strategy": "static", "version": "v1"}}, overrides=routing_store.live_overrides())
    assert svc.resolve("m", None, None) == ("m", "v1")
    routing_store.upsert("m", {"strategy": "static", "version": "v7"})
    assert svc.resolve("m", None, None) == ("m", "v7")
    assert json.loads(f.read_text())["m"]["version"] == "v7"
