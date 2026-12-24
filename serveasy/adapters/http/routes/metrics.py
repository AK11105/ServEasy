from fastapi import APIRouter, Request, HTTPException
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response

from serveasy.security.permissions import require_scope
from serveasy.core.metrics import REGISTRY

router = APIRouter()

@router.get("/metrics")
def metrics():
    return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)