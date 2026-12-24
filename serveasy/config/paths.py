"""Where models live on disk. One definition, used by the server and the CLI."""
from __future__ import annotations

import os
from pathlib import Path


def models_dir(explicit: str | Path | None = None) -> Path:
    """Explicit argument, else the MODELS_DIR environment variable, else ./models."""
    return Path(explicit or os.environ.get("MODELS_DIR") or "models")


def routes_file() -> Path:
    """Routing rules written by `serveasy deploy`: ROUTING_FILE, else <models dir>/routes.json."""
    explicit = os.environ.get("ROUTING_FILE")
    return Path(explicit) if explicit else models_dir() / "routes.json"
