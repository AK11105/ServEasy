"""Turn `name` or `name:version` into a deployed model, and read what was recorded about it."""
from __future__ import annotations

import re
from pathlib import Path

from serveasy.config.paths import models_dir
from serveasy.services import deploy_metadata


def versions_of(name: str, models_root: str | None = None) -> list[str]:
    root = models_dir(models_root) / name
    if not root.is_dir():
        return []
    found = [d.name for d in root.iterdir() if d.is_dir() and (d / "definition.py").is_file()]
    return sorted(found, key=lambda v: (int(v[1:]) if re.fullmatch(r"v\d+", v) else -1, v))


def resolve_ref(ref: str, models_root: str | None = None) -> tuple[str, str]:
    """'sentiment' -> ('sentiment', latest); 'sentiment:v2' -> ('sentiment', 'v2'). Raises ValueError."""
    name, _, version = ref.partition(":")
    versions = versions_of(name, models_root)
    if not versions:
        deployed = sorted(d.name for d in models_dir(models_root).glob("*") if d.is_dir()) if models_dir(models_root).is_dir() else []
        hint = f" Deployed: {', '.join(deployed)}." if deployed else " Nothing is deployed yet."
        raise ValueError(f"No deployed model named {name!r}.{hint}")
    if not version:
        return name, versions[-1]
    if version not in versions:
        raise ValueError(f"{name!r} has no version {version!r}. Versions: {', '.join(versions)}")
    return name, version


def record_of(name: str, version: str, models_root: str | None = None) -> dict:
    """metadata.json for a deployed model, or a minimal record when it has none (hand-written definitions)."""
    return deploy_metadata.read(name, version, models_root) or {"name": name, "version": version}


def looks_like_ref(arg: str) -> bool:
    """False for an existing path (an artifact), True for a model reference."""
    return not Path(arg).exists()
