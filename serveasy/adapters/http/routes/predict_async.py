from fastapi import APIRouter, Depends, Request, HTTPException
from uuid import UUID

from serveasy.adapters.http.schemas import PredictAsyncRequest, PredictAsyncResponse, PredictAsyncStatusResponse
from serveasy.adapters.http.deps import get_async_service
from serveasy.security.permissions import require_scope, can_access_job
from serveasy.services import PredictionError
from serveasy.domain.jobs.job_state import JobStatus

router = APIRouter()


@router.post("/predict/async", response_model=PredictAsyncResponse)
async def submit_async(
    request: PredictAsyncRequest,
    http_request: Request,
    service=Depends(get_async_service),
):
    require_scope(http_request.state.identity, "predict")
    try:
        job_id = await service.submit(
            model=request.model,
            version=request.version,
            payload=request.data,
            tenant_id=http_request.state.identity.tenant_id,
        )
    except PredictionError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return PredictAsyncResponse(job_id=str(job_id))


@router.get("/predict/async/{job_id}", response_model=PredictAsyncStatusResponse)
async def get_status(
    job_id: UUID,
    http_request: Request,
    service=Depends(get_async_service),
):
    require_scope(http_request.state.identity, "predict")
    try:
        job = await service.get(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Job Not Found")
    if not can_access_job(http_request.state.identity, job):
        raise HTTPException(status_code=404, detail="Job Not Found")
    return PredictAsyncStatusResponse(
        job_id=str(job.id),
        status=job.status.value,
        model=job.model_name,
        version=job.model_version,
        created_at=job.created_at,
        result=job.result if job.status == JobStatus.SUCCEEDED else None,
        error_message=job.error_message if job.status == JobStatus.FAILED else None,
    )
