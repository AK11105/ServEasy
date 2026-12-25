"""
Rate-limit middleware.

Selects Redis-backed or in-process limiter based on REDIS_URL env var.
Falls back to in-process when Redis is unavailable, and logs a warning so
operators know the degraded mode is active (Fix 2).
"""
import logging
import os

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from serveasy.security.rate_limit import make_rate_limiter

_log = logging.getLogger(__name__)
_redis_client = None
_rate_limit_mode: str = "local"  # "local" | "distributed"


def _get_redis_client():
    global _redis_client
    if _redis_client is not None:
        return _redis_client
    redis_url = os.environ.get("REDIS_URL", "").strip()
    if not redis_url:
        return None
    try:
        import redis
        _redis_client = redis.from_url(redis_url, socket_connect_timeout=1)
        _redis_client.ping()
        return _redis_client
    except Exception:
        return None


def _per_second() -> int:
    """Requests per second per tenant on /predict. RATE_LIMIT_PER_SECOND, default 10; 0 turns the limits off."""
    try:
        return max(0, int(os.environ.get("RATE_LIMIT_PER_SECOND", "10")))
    except ValueError:
        return 10


def _build_limits():
    global _rate_limit_mode
    rc = _get_redis_client()
    if rc is None:
        _log.warning(
            "Rate limiting is per-process only. "
            "Set REDIS_URL for distributed enforcement."
        )
        _rate_limit_mode = "local"
    else:
        _rate_limit_mode = "distributed"
    n = _per_second()
    if n == 0:
        return {}
    half = max(1, n // 2)
    return {
        "/predict": make_rate_limiter(rate=n, per_seconds=1, name="predict", redis_client=rc),
        "/predict/batch": make_rate_limiter(rate=half, per_seconds=1, name="predict_batch", redis_client=rc),
        "/predict/async": make_rate_limiter(rate=n, per_seconds=1, name="predict_async", redis_client=rc),
        "/predict/async/batch": make_rate_limiter(rate=half, per_seconds=1, name="predict_async_batch", redis_client=rc),
        "/models": make_rate_limiter(rate=max(2, n // 5), per_seconds=1, name="models", redis_client=rc),
        "/metrics": make_rate_limiter(rate=10, per_seconds=10, name="metrics", redis_client=rc),
    }


LIMITS = _build_limits()


class RateLimitMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        identity = getattr(request.state, "identity", None)
        if not identity:
            return await call_next(request)

        limiter = LIMITS.get(request.url.path)
        rate_key = getattr(identity, "tenant_id", identity.api_key)
        if limiter and not limiter.allow(rate_key):
            return JSONResponse(
                {"detail": "Rate Limit Exceeded"},
                status_code=429,
                headers={"X-RateLimit-Mode": _rate_limit_mode},
            )
        response = await call_next(request)
        response.headers["X-RateLimit-Mode"] = _rate_limit_mode
        return response
