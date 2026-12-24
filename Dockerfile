# ── Stage 1: build deps ──────────────────────────────────────────────────────
FROM python:3.12-slim AS builder
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN pip install --no-cache-dir uv && uv sync --frozen --no-dev --extra frameworks

# ── Stage 2: runtime ─────────────────────────────────────────────────────────
FROM python:3.12-slim
RUN useradd -m -u 1000 appuser && \
    apt-get update && apt-get upgrade -y && apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /app/.venv .venv
COPY serveasy/ serveasy/

# Directory for user-deployed model artifacts (mount as a volume in production)
RUN mkdir -p /app/models /app/instance && chown -R appuser:appuser /app/models /app/instance

USER appuser
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MODELS_DIR=/app/models

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "serveasy.adapters.http.app:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
