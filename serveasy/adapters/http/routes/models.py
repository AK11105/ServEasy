from fastapi import APIRouter, Depends, HTTPException
from fastapi import Request

from serveasy.adapters.http.deps import get_prediction_service
from serveasy.services import PredictionService
from serveasy.security.permissions import require_scope

router = APIRouter()

@router.get("/models")
def list_models(
    http_request: Request,
    service: PredictionService = Depends(get_prediction_service),
):
    """
    List all available models and versions
    Read Only, discovery endpoint
    """
    require_scope(http_request.state.identity, "read_models")
    registry = service._registry
    
    models = [
        {"name": name, "version": version}
        for name, version in registry.list_models()
    ]
    
    return {"models": models}


@router.get("/models/{name}/{version}/metadata")
def model_metadata(
    name: str,
    version: str,
    http_request: Request,
    service: PredictionService = Depends(get_prediction_service),
):
    """
    What was deployed: framework, input/output hints, device, routing, artifact hash and size.
    Models deployed with `serveasy deploy` have a full record; built-in or hand-written ones
    return only their name and version.
    """
    require_scope(http_request.state.identity, "read_models")
    registry = service._registry
    if (name, version) not in registry.list_models():
        # deployed after startup? one rescan before answering 404
        registry.rescan()
        if (name, version) not in registry.list_models():
            raise HTTPException(status_code=404, detail=f"Model '{name}' with version '{version}' not found.")
    from serveasy.services.deploy_metadata import read
    record = read(name, version, registry._models_dir)
    if record is None:
        return {"name": name, "version": version, "recorded": False}
    return {**record, "recorded": True}