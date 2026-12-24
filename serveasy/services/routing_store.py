"""Routing rules stored as data next to the models (not in package source).

`serveasy deploy` writes rules here; the server re-reads the file when it changes, so a
new deployment is routable without a restart. Built-in defaults in serveasy/config/routing.py
are the base; entries in this file override them by model name.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Callable

from serveasy.config.paths import routes_file

_VALID = {"static", "canary", "ab"}


def load(path: Path | None = None) -> dict:
    p = path or routes_file()
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return {k: v for k, v in data.items() if isinstance(v, dict) and v.get("strategy") in _VALID}


def upsert(name: str, entry: dict, path: Path | None = None) -> Path:
    p = path or routes_file()
    p.parent.mkdir(parents=True, exist_ok=True)
    data = load(p)
    data[name] = entry
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(p)
    return p


def _previous_version(entry: dict | None) -> str | None:
    if not entry:
        return None
    s = entry.get("strategy")
    if s == "static":
        return entry.get("version")
    if s == "canary":
        return entry.get("primary")
    if s == "ab":
        variants = entry.get("variants") or {}
        return max(variants, key=variants.get) if variants else None
    return None


def build_entry(version: str, strategy: str, previous: dict | None) -> tuple[dict, str | None]:
    """
    Routing entry for a newly deployed version. Returns (entry, note).
    canary and ab split traffic between the previously routed version and the new one;
    with no earlier version there is nothing to split, so the entry is static (with a note).
    """
    prev = _previous_version(previous)
    if strategy == "static":
        return {"strategy": "static", "version": version}, None
    if prev is None or prev == version:
        note = (f"no earlier version to {strategy} against; routing {version} statically. "
                f"Deploy another version to split traffic.")
        return {"strategy": "static", "version": version}, note
    if strategy == "canary":
        return {"strategy": "canary", "primary": prev, "canary": version, "canary_percent": 10}, None
    return {"strategy": "ab", "variants": {prev: 50, version: 50}}, None


def live_overrides() -> Callable[[], dict]:
    """A loader that re-reads the routes file only when its mtime changes."""
    lock = threading.Lock()
    state: dict = {"mtime": None, "path": None, "data": {}}

    def get() -> dict:
        p = routes_file()
        try:
            mtime = p.stat().st_mtime_ns
        except OSError:
            mtime = None
        with lock:
            if state["path"] != p or state["mtime"] != mtime:
                state["data"] = load(p) if mtime is not None else {}
                state["path"], state["mtime"] = p, mtime
            return state["data"]

    return get
