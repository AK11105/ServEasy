"""The record `serveasy deploy` leaves next to every model: models/<name>/<version>/metadata.json.

The server reads it for GET /models/{name}/{version}/metadata, and for the execution device chosen
with `deploy --device`. Hand-written definitions without a record still work; they just have no metadata.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from serveasy.config.paths import models_dir

FILE = "metadata.json"
SCHEMA = 1

_device_cache: dict[tuple[str, str], tuple[float, str | None]] = {}


def _artifact_info(artifact: Path) -> dict:
    if artifact.is_dir():
        files = sorted(p for p in artifact.rglob("*") if p.is_file())
        h = hashlib.sha256()
        for p in files:
            h.update(str(p.relative_to(artifact)).encode())
            h.update(_sha256(p).encode())
        return {"file": artifact.name, "directory": True, "files": len(files),
                "size_bytes": sum(p.stat().st_size for p in files), "sha256": h.hexdigest()}
    return {"file": artifact.name, "size_bytes": artifact.stat().st_size, "sha256": _sha256(artifact)}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build(meta, answers, artifact: Path, generated_by: str, validated: bool = True) -> dict:
    """Assemble the record. `generated_by` is "template", "llm" or "scaffold"."""
    try:
        from importlib.metadata import version as _v
        serveasy_version = _v("serveasy")
    except Exception:
        serveasy_version = None
    return {
        "schema": SCHEMA,
        "name": answers.name,
        "version": answers.version,
        "framework": _plain(meta.framework),
        "class_name": meta.class_name,
        "input_hint": _plain(meta.input_hint),
        "output_hint": _plain(meta.output_hint),
        "provenance": {
            f: {"source": getattr(getattr(meta, f), "source", None),
                "confidence": getattr(getattr(meta, f), "confidence", None)}
            for f in ("framework", "input_hint", "output_hint")
            if hasattr(getattr(meta, f, None), "source")
        },
        "feature_count": meta.feature_count,
        "class_labels": _jsonable(meta.class_labels),
        "pipeline": list(meta.class_hierarchy or []),
        "device": answers.device,
        "routing": answers.routing,
        "sample_input": answers.sample_input,
        "components": (getattr(meta, "raw_facts", {}) or {}).get("components"),
        "artifact": _artifact_info(artifact),
        "generated_by": generated_by,
        "validated": validated,
        "deployed_at": datetime.now(timezone.utc).isoformat(),
        "serveasy_version": serveasy_version,
    }


def _plain(value):
    """Inspector fields carry provenance (FieldValue); the record keeps the plain value."""
    return _jsonable(getattr(value, "value", value))


def _jsonable(value):
    try:
        json.dumps(value)
        return value
    except TypeError:
        return [str(v) for v in value] if isinstance(value, (list, tuple, set)) else str(value)


def write(dest_dir: Path, record: dict) -> Path:
    path = Path(dest_dir) / FILE
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return path


def read(name: str, version: str, root: str | Path | None = None) -> dict | None:
    path = models_dir(root) / name / version / FILE
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def device_for(name: str, version: str) -> str | None:
    """The device chosen at deploy time ("cpu"/"gpu"), or None. Re-read only when the file changes."""
    path = models_dir() / name / version / FILE
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return None
    cached = _device_cache.get((name, version))
    if cached and cached[0] == mtime:
        return cached[1]
    record = read(name, version)
    device = record.get("device") if record else None
    _device_cache[(name, version)] = (mtime, device)
    return device
