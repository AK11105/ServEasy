"""Issues #61 and #35: inspection and LLM generation are cached by artifact hash."""
from __future__ import annotations

import pickle
import types
from unittest.mock import MagicMock

import pytest

from serveasy.cli.core import cache

pytestmark = pytest.mark.uses_cache


def _model(tmp_path, name="m.pkl", payload=None):
    p = tmp_path / name
    p.write_bytes(pickle.dumps(payload or {"a": 1}, protocol=4))
    return p


def test_hash_changes_with_content_and_covers_directories(tmp_path):
    a = _model(tmp_path)
    h1 = cache.artifact_hash(a)
    a.write_bytes(b"different")
    assert cache.artifact_hash(a) != h1
    d = tmp_path / "d"
    d.mkdir()
    (d / "x.json").write_text("1")
    h2 = cache.artifact_hash(d)
    (d / "x.json").write_text("2")
    assert cache.artifact_hash(d) != h2


def test_inspection_second_call_skips_the_subprocess(tmp_path, monkeypatch):
    import subprocess

    from serveasy.cli.core import inspector

    art = _model(tmp_path)
    calls = []
    real = subprocess.run
    monkeypatch.setattr(inspector.subprocess, "run", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    first = inspector.inspect_artifact(str(art))
    second = inspector.inspect_artifact(str(art))
    assert len(calls) == 1
    assert first.class_name == second.class_name and second.artifact_path == str(art.resolve())


def test_changed_file_or_flag_is_a_miss(tmp_path, monkeypatch):
    import subprocess

    from serveasy.cli.core import inspector

    art = _model(tmp_path)
    calls = []
    real = subprocess.run
    monkeypatch.setattr(inspector.subprocess, "run", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    inspector.inspect_artifact(str(art))
    inspector.inspect_artifact(str(art), framework_hint="sklearn")
    art.write_bytes(pickle.dumps({"b": 2}, protocol=4))
    inspector.inspect_artifact(str(art))
    assert len(calls) == 3


def test_dangerous_loads_are_never_cached(tmp_path):
    from serveasy.cli.core import inspector

    art = _model(tmp_path)
    inspector.inspect_artifact(str(art), allow_dangerous=True)
    assert not (cache.cache_dir() / "inspect").exists()


def test_generation_is_cached_and_prompt_change_misses(tmp_path, monkeypatch):
    from serveasy.cli.core import agent
    from serveasy.cli.core.inspector import inspect_artifact

    art = _model(tmp_path)
    meta = inspect_artifact(str(art))
    monkeypatch.setenv("GROQ_API_KEY", "x")
    create = MagicMock(return_value=types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(
        content="def load(self):\n    self.m = 1\n\ndef predict(self, data):\n    return data"))]))
    monkeypatch.setattr(agent, "Groq", lambda api_key: types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create))))
    a = agent.generate(meta, "m.pkl", sample_input="1")
    b = agent.generate(meta, "m.pkl", sample_input="1")
    assert create.call_count == 1 and a.load_body == b.load_body
    agent.generate(meta, "m.pkl", sample_input="2")
    assert create.call_count == 2


def test_an_unwritable_cache_never_breaks_a_deploy(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "cache_dir", lambda: tmp_path / "file-not-dir" / "x")
    (tmp_path / "file-not-dir").write_text("blocker")
    cache.put("inspect", "k", {"a": 1})
    assert cache.get("inspect", "k") is None
