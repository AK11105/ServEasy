"""Small on-disk caches for the CLI, keyed by the artifact's content hash.

Two things are cached: the result of inspecting an artifact (issue #61) and the code an LLM
generated for it (issue #35). A changed file, a changed flag, a different prompt or a different
model is a different key, so a stale entry is never served. Nothing here talks to the network.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

INSPECT_VERSION = "3"          # bump when the inspector's output shape changes
PROMPT_VERSION = "1"           # bump when the generation prompt changes
ENABLED = os.environ.get("SERVEASY_CACHE", "1") != "0"   # SERVEASY_CACHE=0 turns both caches off


def cache_dir() -> Path:
    return Path.home() / ".cache" / "serveasy"


def artifact_hash(path: str | Path) -> str:
    """SHA-256 of a file, or of every file in a directory (names and bytes, in sorted order)."""
    p = Path(path)
    h = hashlib.sha256()
    files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file())
    for f in files:
        if p.is_dir():
            h.update(f.relative_to(p).as_posix().encode())
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def key(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def get(kind: str, k: str):
    if not ENABLED:
        return None
    f = cache_dir() / kind / f"{k}.json"
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def put(kind: str, k: str, value) -> None:
    if not ENABLED:
        return
    try:
        d = cache_dir() / kind
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{k}.json").write_text(json.dumps(value), encoding="utf-8")
    except (OSError, TypeError, ValueError):
        pass  # a cache must never break a deploy
