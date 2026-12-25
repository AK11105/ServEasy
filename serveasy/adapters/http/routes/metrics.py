from fastapi import APIRouter, Request, HTTPException
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response

from serveasy.security.permissions import require_scope
from serveasy.core.metrics import REGISTRY, refresh_job_gauges
from serveasy.adapters.http.deps import get_job_service

router = APIRouter()

@router.get("/metrics")
async def metrics():
    try:
        refresh_job_gauges(await get_job_service().count_by_status())
    except Exception:
        # Metrics must stay scrapable even if the job store is briefly unavailable.
        pass
    return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)