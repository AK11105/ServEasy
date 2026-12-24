from fastapi import APIRouter, Depends, HTTPException, Request

from serveasy.adapters.http.schemas import PredictAsyncBatchRequest, PredictAsyncResponse
from serveasy.adapters.http.deps import get_async_service
from serveasy.security.permissions import require_scope
from serveasy.services import PredictionError

router = APIRouter()


@router.post("/predict/async/batch", response_model=PredictAsyncResponse)
async def submit_async_batch(
    request: PredictAsyncBatchRequest,
    http_request: Request,
    service=Depends(get_async_service),
):
    require_scope(http_request.state.identity, "predict")
    try:
        job_id = await service.submit_batch(
            model=request.model,
            version=request.version,
            payloads=request.items,
            tenant_id=http_request.state.identity.tenant_id,
        )
    except PredictionError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return PredictAsyncResponse(job_id=str(job_id))
