from fastapi import APIRouter, Depends, HTTPException, Request
from uuid import UUID

from serveasy.adapters.http.deps import get_job_service
from serveasy.security.permissions import can_access_job, require_scope
from serveasy.services.job_service import JobService

router = APIRouter(prefix="/jobs", tags=["jobs"])


@router.get("/{job_id}")
async def get_job(
    job_id: UUID,
    http_request: Request,
    service: JobService = Depends(get_job_service),
):
    require_scope(http_request.state.identity, "predict")
    try:
        job = await service.get_job(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Job Not Found")
    # A job that belongs to another tenant looks the same as a job that does not exist.
    if not can_access_job(http_request.state.identity, job):
        raise HTTPException(status_code=404, detail="Job Not Found")
    return {
        "job_id": str(job.id),
        "status": job.status,
        "model": job.model_name,
        "version": job.model_version,
        "created_at": job.created_at,
    }
