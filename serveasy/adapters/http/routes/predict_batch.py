from fastapi import APIRouter, Depends, HTTPException, Request

from serveasy.adapters.http.schemas import PredictBatchResponse, PredictBatchRequest
from serveasy.adapters.http.deps import get_prediction_service
from serveasy.services.prediction_service import (
    PredictionError, PredictionService, InferenceExecutionError, InferenceTimeoutError, InvalidInputError,
)
from serveasy.security.permissions import require_scope

router = APIRouter()


@router.post("/predict/batch", response_model=PredictBatchResponse)
async def predict_batch(
    request: PredictBatchRequest,
    http_request: Request,
    service: PredictionService = Depends(get_prediction_service),
):
    try:
        require_scope(http_request.state.identity, "predict")
        results = await service.predict_batch(
            model_name=request.model,
            version=request.version,
            payloads=request.items,
            request_id=http_request.state.request_id,
            tenant_id=http_request.state.identity.tenant_id,
        )
        return PredictBatchResponse(results=results)
    except InferenceTimeoutError as e:
        raise HTTPException(status_code=504, detail=str(e))
    except InferenceExecutionError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except InvalidInputError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except PredictionError as e:
        raise HTTPException(status_code=400, detail=str(e))
