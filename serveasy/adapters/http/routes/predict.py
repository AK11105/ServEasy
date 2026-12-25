from fastapi import APIRouter, Depends, HTTPException, status, Request

from serveasy.adapters.http.schemas import PredictRequest, PredictResponse
from serveasy.services import (
    PredictionError, PredictionService, InferenceExecutionError, InferenceTimeoutError, InvalidInputError,
)
from serveasy.adapters.http.deps import get_prediction_service
from serveasy.security.permissions import require_scope

router = APIRouter()


@router.post(
    "/predict",
    response_model=PredictResponse,
    status_code=status.HTTP_200_OK,
)
async def predict(
    request: PredictRequest,
    http_request: Request,
    service: PredictionService = Depends(get_prediction_service),
):
    require_scope(http_request.state.identity, "predict")
    try:
        result = await service.predict(
            model_name=request.model,
            version=request.version,
            payload=request.data,
            request_id=http_request.state.request_id,
            timeout_s=None,
            tenant_id=http_request.state.identity.tenant_id,
        )
        return PredictResponse(result=result)
    except InferenceTimeoutError as e:
        raise HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail=str(e))
    except InferenceExecutionError as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )
    except InvalidInputError as e:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(e))
    except PredictionError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )
