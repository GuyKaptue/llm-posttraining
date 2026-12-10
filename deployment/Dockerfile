FROM python:3.11-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
RUN useradd -m -u 1000 appuser

FROM base AS deps
COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir -r requirements.txt

FROM base AS runtime
COPY --from=deps /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=deps /usr/local/bin /usr/local/bin
COPY src ./src
COPY configs ./configs
COPY data ./data
COPY deployment ./deployment
ENV PYTHONPATH=/app/src
USER appuser
EXPOSE 8000
# Default: dry-run serving command; override with real config/model mount.
CMD ["python", "-m", "llmpt.serve", "--config", "configs/qwen25_0_5b/serve.yaml"]
