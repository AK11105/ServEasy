"""Found by deploying eight models at once into one folder: routes.json lost a rule.

Each deploy read the file, added its rule and wrote it back, so two at the same moment overwrote each other.
"""
from __future__ import annotations

import json
import subprocess
import sys

import pytest

from conftest import ROOT

_WORKER = """
import sys
from pathlib import Path
from serveasy.services import routing_store
path, name = Path(sys.argv[1]), sys.argv[2]
for round_ in range(5):
    routing_store.update(f"{name}-{round_}", lambda previous: {"strategy": "static", "version": "v1"}, path)
"""


def test_parallel_processes_keep_every_rule(tmp_path):
    routes = tmp_path / "routes.json"
    env = {"PYTHONPATH": str(ROOT), "SYSTEMROOT": "C:\\Windows", "PATH": ""}
    procs = [subprocess.Popen([sys.executable, "-c", _WORKER, str(routes), f"m{i}"], env=env) for i in range(24)]   # 24 at once: on Windows a lock being deleted raises PermissionError, not FileExistsError
    assert [p.wait(timeout=300) for p in procs] == [0] * 24
    data = json.loads(routes.read_text(encoding="utf-8"))
    assert len(data) == 120, sorted(set(f"m{i}-{r}" for i in range(24) for r in range(5)) - set(data))
    assert not list(tmp_path.glob("*.lock")) and not list(tmp_path.glob("*.tmp"))


def test_a_stale_lock_from_a_dead_process_is_taken_over(tmp_path):
    import os
    import time
    from serveasy.services import routing_store
    routes = tmp_path / "routes.json"
    lock = tmp_path / "routes.json.lock"
    lock.write_text("", encoding="utf-8")
    old = time.time() - 120
    os.utime(lock, (old, old))
    routing_store.update("a", lambda previous: {"strategy": "static", "version": "v1"}, routes)
    assert "a" in json.loads(routes.read_text(encoding="utf-8")) and not lock.exists()


def test_the_previous_rule_is_read_inside_the_lock(tmp_path):
    from serveasy.services import routing_store
    routes = tmp_path / "routes.json"
    routing_store.update("m", lambda p: routing_store.build_entry("v1", "static", p)[0], routes)
    routing_store.update("m", lambda p: routing_store.build_entry("v2", "canary", p)[0], routes)
    assert json.loads(routes.read_text(encoding="utf-8"))["m"] == {"strategy": "canary", "primary": "v1", "canary": "v2", "canary_percent": 10}


@pytest.mark.parametrize("bad", ["con", "CON", "nul.txt", "com1", "lpt9", "model.", "a/b", "..", "-x", "ü"])
def test_names_that_are_not_portable_are_refused(bad):
    from serveasy.cli.core.prompts import _validate_path_component
    with pytest.raises(ValueError):
        _validate_path_component("--name", bad)


@pytest.mark.parametrize("good", ["iris", "my-model_2", "v1.2", "A9", "console", "communication"])
def test_ordinary_names_still_work(good):
    from serveasy.cli.core.prompts import _validate_path_component
    _validate_path_component("--name", good)
