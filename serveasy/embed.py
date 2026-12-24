"""Serve ServEasy models from inside an existing FastAPI app: no second server, no extra port.

    from fastapi import FastAPI
    from serveasy.embed import mount_models

    app = FastAPI()
    mount_models(app, models_dir="models", prefix="/ml")

    # POST /ml/sentiment/predict        {"data": "great film"}  ->  {"result": 1, "model": "sentiment", "version": "v1"}
    # POST /ml/sentiment/predict/batch  {"items": ["a", "b"]}   ->  {"results": [...], "model": ..., "version": ...}
    # GET  /ml                                                  ->  {"models": [{"name": ..., "version": ...}]}

The host app owns authentication, rate limiting and the process: pass FastAPI `dependencies`
(for example `[Depends(require_user)]`) to protect the routes. Models are found the same way
`serveasy serve` finds them, versions are routed by the same rules (routes.json from
`serveasy deploy`), and a model deployed later is found on its first request.
There is no job store and no async queue here; for those, run `serveasy serve`.
"""
from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Optional, Sequence

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from serveasy.config.routing import ROUTES
from serveasy.domain.registry.registry import ModelNotFoundError, ModelRegistry
from serveasy.domain.validation import ValidationError
from serveasy.services.routing_service import RoutingService
from serveasy.services.routing_store import live_overrides


class _One(BaseModel):
    data: Any
    version: Optional[str] = None


class _Many(BaseModel):
    items: list = Field(min_length=1, max_length=256)
    version: Optional[str] = None


def build_router(
    *,
    models_dir: str | Path | None = None,
    dependencies: Sequence[Any] | None = None,
) -> APIRouter:
    registry = ModelRegistry(models_dir=models_dir)
    router_rules = RoutingService(ROUTES, overrides=live_overrides())
    router = APIRouter(dependencies=list(dependencies or []))

    def _pipeline(request: Request, model: str, version: str | None):
        # A/B routing needs a stable key; use the caller's address, or a fresh one per request.
        key = request.headers.get("X-Request-ID") or (request.client.host if request.client else str(uuid.uuid4()))
        try:
            name, resolved = router_rules.resolve(model, version, identity_key=key)
            return name, resolved, registry.get(name, resolved)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except ModelNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e))

    @router.get("")
    async def list_models():
        return {"models": [{"name": n, "version": v} for n, v in registry.list_models()]}

    @router.post("/{model}/predict")
    async def predict(model: str, body: _One, request: Request):
        name, version, pipeline = _pipeline(request, model, body.version)
        try:
            result = await run_in_threadpool(pipeline.run, body.data)
        except ValidationError as e:
            raise HTTPException(status_code=400, detail=f"Invalid input: {e}")
        return {"result": result, "model": name, "version": version}

    @router.post("/{model}/predict/batch")
    async def predict_batch(model: str, body: _Many, request: Request):
        name, version, pipeline = _pipeline(request, model, body.version)
        try:
            results = await run_in_threadpool(pipeline.run_batch, body.items)
        except ValidationError as e:
            raise HTTPException(status_code=400, detail=f"Invalid input: {e}")
        return {"results": results, "model": name, "version": version}

    router.registry = registry  # type: ignore[attr-defined]  (handy for tests and reloads)
    return router


def mount_models(
    app: FastAPI,
    *,
    models_dir: str | Path | None = None,
    prefix: str = "/ml",
    dependencies: Sequence[Any] | None = None,
    tags: Sequence[str] = ("serveasy",),
) -> APIRouter:
    """Add the model routes to `app` under `prefix` and return the router."""
    router = build_router(models_dir=models_dir, dependencies=dependencies)
    app.include_router(router, prefix=prefix, tags=list(tags))
    return router
