"""serveasy serve: start the API server."""
from __future__ import annotations

import os
import sys




def run_serve(*, host: str = "127.0.0.1", port: int = 8000, models_dir: str | None = None, reload: bool = False) -> None:
    if models_dir:
        os.environ["MODELS_DIR"] = models_dir

    try:
        import uvicorn
    except ImportError:  # pragma: no cover - uvicorn is a core dependency
        print("Error: uvicorn is not installed.", file=sys.stderr)
        sys.exit(1)

    from serveasy.config.paths import models_dir as resolve_models_dir
    folder = resolve_models_dir()
    print(f"ServEasy: serving models from {folder.resolve()}")
    if not os.environ.get("API_KEYS", "").strip():
        if os.environ.get("ENV") == "production":
            print("Error: API_KEYS must be set when ENV=production.", file=sys.stderr)
            sys.exit(1)
        print("ServEasy: API_KEYS is not set, so the development keys are active "
              "(dev-key, admin-key). Set API_KEYS before exposing this server.")

    uvicorn.run(
        "serveasy.adapters.http.app:app",
        host=host, port=port, reload=reload, access_log=False,
    )
