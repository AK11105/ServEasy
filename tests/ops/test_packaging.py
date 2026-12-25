"""The package must work when installed, not just from a checkout."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from conftest import ROOT  # repository root, defined once in tests/conftest.py


def test_every_python_file_in_the_package_is_importable_as_serveasy():
    bad = []
    for p in (ROOT / "serveasy").rglob("*.py"):
        parts = p.relative_to(ROOT).with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        mod = ".".join(parts)
        if mod.endswith("__main__") or ".definitions." in mod:
            continue
        r = subprocess.run([sys.executable, "-c", f"import {mod}"], capture_output=True, text=True, cwd=ROOT)
        if r.returncode != 0 and "No module named" in r.stderr and "serveasy" in r.stderr.split("No module named")[-1]:
            bad.append((mod, r.stderr.strip().splitlines()[-1]))
    assert not bad, bad


def test_no_source_directory_is_hidden_from_the_wheel_by_gitignore():
    """hatch honours .gitignore; a rule like `models/` or `logs/` silently drops source packages."""
    r = subprocess.run(["git", "check-ignore", "-v", "--no-index", *[
        str(p.relative_to(ROOT)) for p in (ROOT / "serveasy").rglob("*.py")
    ]], capture_output=True, text=True, cwd=ROOT)
    assert r.stdout.strip() == "", r.stdout


def test_serve_command_is_registered():
    r = subprocess.run([sys.executable, "-m", "serveasy.cli", "serve", "--help"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0 and "--models-dir" in r.stdout


def test_tracing_setup_is_a_noop_without_the_sdk(monkeypatch):
    import builtins
    real = builtins.__import__

    def fake(name, *a, **k):
        if name.startswith("opentelemetry.sdk"):
            raise ImportError(name)
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    from serveasy.core import tracing
    assert tracing._otel_available() is False
    tracing.setup_tracing(None)  # must not raise
