import asyncio
import time
from typing import Any

from serveasy.domain.registry.registry import ModelRegistry, ModelNotFoundError
from serveasy.domain.validation import ValidationError
from serveasy.execution.executor import ExecutionTimeoutError, InferenceExecutor
from serveasy.services.routing_service import RoutingService
from serveasy.services.job_service import JobService
from serveasy.execution.execution_policy import ExecutionPolicy
from serveasy.domain.jobs.job_state import JobStatus
from serveasy.core.metrics import (
    INFERENCE_REQUESTS,
    INFERENCE_ERRORS,
    INFERENCE_LATENCY,
)
from serveasy.core.tracing import get_tracer
from serveasy.core import context
from serveasy.core.logging import get_logger
from serveasy.config.sla import SLA_TIMEOUTS, DEFAULT_TIMEOUT_S

logger = get_logger(__name__)

_COMPONENT = "PredictionService"
_UNKNOWN_TENANT = "unknown"


class PredictionError(Exception):
    pass


class InferenceExecutionError(PredictionError):
    pass


class InvalidInputError(PredictionError):
    """The model itself refused the caller's data (HTTP 422): a wrong feature count, a missing key, a bad type.
    The model's own message is passed on, because it is what tells the caller what to fix."""


# What a loaded model raises when it does not like what it was given. Anything else is a fault on our side (500).
# Only exceptions from running the caller's data count: a broken definition.py or load() is never the caller's doing.
_INPUT_ERRORS = (ValueError, TypeError, KeyError, IndexError)


class _Rejected(Exception):
    """Wraps what a model raised while processing the caller's data, so it can be told from a fault in loading it."""


def _guard(call):
    try:
        return call()
    except ValidationError:
        raise                       # the request itself was malformed (e.g. bad base64): that has its own 400
    except _INPUT_ERRORS as e:
        raise _Rejected(e) from e


def _input_message(e: Exception) -> str:
    original = e.__cause__ if isinstance(e, _Rejected) and e.__cause__ is not None else e
    return f"The model could not process this input: {type(original).__name__}: {str(original)[:300]}"


class InferenceTimeoutError(InferenceExecutionError):
    """The model did not answer within its time budget (HTTP 504, not a server fault)."""


def _resolve_timeout(model_name: str, version: str, request_timeout: float | None) -> float | None:
    if request_timeout is not None:
        return request_timeout
    key = f"{model_name}:{version}"
    if key in SLA_TIMEOUTS:
        return SLA_TIMEOUTS[key]
    return DEFAULT_TIMEOUT_S


class PredictionService:
    def __init__(
        self,
        registry: ModelRegistry,
        executor: InferenceExecutor,
        routing_service: RoutingService,
        execution_policy: ExecutionPolicy,
        job_service: JobService,
    ):
        self._registry = registry
        self._router = routing_service
        self._execution_policy = execution_policy
        self._job_service = job_service
        self._tracer = get_tracer()

    async def _run_inference_with_existing_job(
        self,
        job_id,
        model_name: str,
        version: str,
        payload: Any,
        timeout_s: float | None,
        request_id: str | None,
        tenant_id: str = _UNKNOWN_TENANT,
    ) -> Any:
        executor = self._execution_policy.resolve(model_name, version)
        effective_timeout = _resolve_timeout(model_name, version, timeout_s)
        INFERENCE_REQUESTS.labels(model_name, version, tenant_id).inc()
        start = time.time()

        with self._tracer.start_as_current_span(f"inference:{model_name}:{version}") as span:
            span.set_attribute("model", model_name)
            span.set_attribute("version", version)
            span.set_attribute("tenant_id", tenant_id)
            if request_id:
                span.set_attribute("request_id", request_id)

            try:
                pipeline = self._registry.get(model_name, version)

                await self._job_service.mark_running(job_id=job_id)

                logger.info(
                    event="PredictionStarted", component=_COMPONENT,
                    request_id=request_id, job_id=str(job_id),
                    model_id=model_name, version=version, executor=getattr(executor, "device", type(executor).__name__),
                )

                # Only the CPU-bound pipeline.run() goes into the thread pool.
                # Off the event loop: a slow model must not stall every other request.
                result = await asyncio.to_thread(
                    executor.submit, lambda: _guard(lambda: pipeline.run(payload)), timeout_s=effective_timeout
                )

                await self._job_service.mark_succeeded(job_id, result)

                latency = time.time() - start
                INFERENCE_LATENCY.labels(model_name, version, tenant_id).observe(latency)
                span.set_attribute("latency_ms", latency * 1000)

                logger.info(
                    event="PredictionCompleted",
                    component=_COMPONENT,
                    request_id=request_id,
                    job_id=str(job_id),
                    model_id=model_name,
                    version=version,
                    tenant_id=tenant_id,
                    latency_ms=latency * 1000,
                    status="success",
                )

                return result

            except ModelNotFoundError as e:
                INFERENCE_ERRORS.labels(model_name, version, "model_not_found", tenant_id).inc()
                await self._job_service.mark_failed(job_id, error_types=type(e).__name__, error_message=str(e))
                span.record_exception(e)
                logger.warning(
                    event="PredictionFailed", component=_COMPONENT,
                    request_id=request_id, job_id=str(job_id), model_id=model_name,
                    version=version, tenant_id=tenant_id, error_type=type(e).__name__, status="failed",
                )
                raise PredictionError(str(e)) from e

            except ExecutionTimeoutError as e:
                INFERENCE_ERRORS.labels(model_name, version, "timeout", tenant_id).inc()
                await self._job_service.mark_failed(job_id, error_types=type(e).__name__, error_message=str(e))
                span.record_exception(e)
                logger.warning(
                    event="PredictionFailed", component=_COMPONENT,
                    request_id=request_id, job_id=str(job_id), model_id=model_name,
                    version=version, tenant_id=tenant_id, error_type=type(e).__name__, status="failed",
                )
                raise InferenceTimeoutError(str(e)) from e

            except ValidationError as e:
                INFERENCE_ERRORS.labels(model_name, version, "invalid_input", tenant_id).inc()
                await self._job_service.mark_failed(job_id, error_types=type(e).__name__, error_message=str(e))
                span.record_exception(e)
                logger.warning(
                    event="PredictionFailed", component=_COMPONENT,
                    request_id=request_id, job_id=str(job_id), model_id=model_name,
                    version=version, tenant_id=tenant_id, error_type=type(e).__name__, status="failed",
                )
                raise PredictionError(f"Invalid input: {e}") from e

            except _Rejected as e:
                INFERENCE_ERRORS.labels(model_name, version, "invalid_input", tenant_id).inc()
                await self._job_service.mark_failed(job_id, error_types=type(e).__name__, error_message=str(e))
                span.record_exception(e)
                logger.warning(
                    event="PredictionFailed", component=_COMPONENT,
                    request_id=request_id, job_id=str(job_id), model_id=model_name,
                    version=version, tenant_id=tenant_id, error_type=type(e).__name__, status="failed",
                )
                raise InvalidInputError(_input_message(e)) from e

            except Exception as e:
                INFERENCE_ERRORS.labels(model_name, version, "inference_error", tenant_id).inc()
                await self._job_service.mark_failed(job_id, error_types=type(e).__name__, error_message=str(e))
                span.record_exception(e)
                logger.error(
                    event="PredictionFailed", component=_COMPONENT,
                    request_id=request_id, job_id=str(job_id), model_id=model_name,
                    version=version, tenant_id=tenant_id, error_type=type(e).__name__, status="failed",
                )
                raise InferenceExecutionError(
                    f"Inference failed for model '{model_name}:{version}'"
                ) from e

    def _route(self, model_name: str, version: str | None, identity_key: str | None) -> tuple[str, str]:
        """Resolve the version to run. A missing or unroutable version is the caller's error (400)."""
        try:
            return self._router.resolve(model_name, version, identity_key=identity_key)
        except ValueError as e:
            raise PredictionError(str(e)) from e

    async def predict(
        self,
        model_name: str,
        version: str,
        payload: Any,
        timeout_s: float | None = None,
        request_id: str | None = None,
        tenant_id: str = _UNKNOWN_TENANT,
    ) -> Any:
        logger.info(
            event="PredictionReceived", component=_COMPONENT,
            request_id=request_id, model_id=model_name, version=version,
        )
        model_name, version = self._route(model_name, version, request_id)
        job_id = await self._job_service.create_job(
            model_name=model_name, model_version=version, payload=payload, tenant_id=tenant_id,
        )
        context.set_correlation_context(job_id=str(job_id))
        return await self._run_inference_with_existing_job(
            job_id=job_id,
            model_name=model_name,
            version=version,
            payload=payload,
            timeout_s=timeout_s,
            request_id=request_id,
            tenant_id=tenant_id,
        )

    async def _run_batch_with_existing_job(
        self,
        job_id,
        model_name: str,
        version: str,
        payloads: list,
        timeout_s: float | None,
        request_id: str | None,
        tenant_id: str = _UNKNOWN_TENANT,
    ) -> list:
        executor = self._execution_policy.resolve(model_name, version)
        effective_timeout = _resolve_timeout(model_name, version, timeout_s)
        INFERENCE_REQUESTS.labels(model_name, version, tenant_id).inc()

        try:
            pipeline = self._registry.get(model_name, version)

            await self._job_service.mark_running(job_id)

            logger.info(
                event="PredictionStarted", component=_COMPONENT,
                request_id=request_id, job_id=str(job_id),
                model_id=model_name, version=version, executor=getattr(executor, "device", type(executor).__name__),
            )

            result = await asyncio.to_thread(
                executor.submit_batch, lambda: _guard(lambda: pipeline.run_batch(payloads)), timeout_s=effective_timeout
            )

            await self._job_service.mark_succeeded(job_id, result)
            logger.info(
                event="PredictionCompleted", component=_COMPONENT,
                request_id=request_id, job_id=str(job_id), model_id=model_name,
                version=version, tenant_id=tenant_id, batch_size=len(payloads), status="success",
            )
            return result

        except ModelNotFoundError as e:
            INFERENCE_ERRORS.labels(model_name, version, "model_not_found", tenant_id).inc()
            await self._job_service.mark_failed(job_id, error_types=type(e).__name__, error_message=str(e))
            logger.warning(
                event="PredictionFailed", component=_COMPONENT,
                request_id=request_id, job_id=str(job_id), model_id=model_name,
                version=version, tenant_id=tenant_id, error_type=type(e).__name__, status="failed",
            )
            raise PredictionError(str(e)) from e

        except ExecutionTimeoutError as e:
            INFERENCE_ERRORS.labels(model_name, version, "timeout", tenant_id).inc()
            await self._job_service.mark_failed(job_id, error_types=type(e).__name__, error_message=str(e))
            logger.warning(
                event="PredictionFailed", component=_COMPONENT,
                request_id=request_id, job_id=str(job_id), model_id=model_name,
                version=version, tenant_id=tenant_id, error_type=type(e).__name__, status="failed",
            )
            raise InferenceTimeoutError(str(e)) from e

        except ValidationError as e:
            INFERENCE_ERRORS.labels(model_name, version, "invalid_input", tenant_id).inc()
            await self._job_service.mark_failed(job_id, error_types=type(e).__name__, error_message=str(e))
            logger.warning(
                event="PredictionFailed", component=_COMPONENT,
                request_id=request_id, job_id=str(job_id), model_id=model_name,
                version=version, tenant_id=tenant_id, error_type=type(e).__name__, status="failed",
            )
            raise PredictionError(f"Invalid input: {e}") from e

        except _Rejected as e:
            INFERENCE_ERRORS.labels(model_name, version, "invalid_input", tenant_id).inc()
            await self._job_service.mark_failed(job_id, error_types=type(e).__name__, error_message=str(e))
            logger.warning(
                event="PredictionFailed", component=_COMPONENT,
                request_id=request_id, job_id=str(job_id), model_id=model_name,
                version=version, tenant_id=tenant_id, error_type=type(e).__name__, status="failed",
            )
            raise InvalidInputError(_input_message(e)) from e

        except Exception as e:
            INFERENCE_ERRORS.labels(model_name, version, "inference_error", tenant_id).inc()
            await self._job_service.mark_failed(job_id, error_types=type(e).__name__, error_message=str(e))
            logger.error(
                event="PredictionFailed", component=_COMPONENT,
                request_id=request_id, job_id=str(job_id), model_id=model_name,
                version=version, tenant_id=tenant_id, error_type=type(e).__name__, status="failed",
            )
            raise InferenceExecutionError(
                f"Batch inference failed for model '{model_name}:{version}'"
            ) from e

    async def predict_batch(
        self,
        model_name: str,
        version: str,
        payloads: list,
        timeout_s: float | None = None,
        request_id: str | None = None,
        tenant_id: str = _UNKNOWN_TENANT,
    ) -> list:
        logger.info(
            event="PredictionReceived", component=_COMPONENT,
            request_id=request_id, model_id=model_name, version=version,
        )
        model_name, version = self._route(model_name, version, request_id)
        job_id = await self._job_service.create_job(
            model_name=model_name, model_version=version, payload=payloads, tenant_id=tenant_id,
        )
        context.set_correlation_context(job_id=str(job_id))
        return await self._run_batch_with_existing_job(
            job_id=job_id,
            model_name=model_name,
            version=version,
            payloads=payloads,
            timeout_s=timeout_s,
            request_id=request_id,
            tenant_id=tenant_id,
        )
