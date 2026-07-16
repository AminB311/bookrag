# BookRAG backend — FastAPI + LangGraph + Chroma.
#
# Multi-stage: the builder compiles wheels into a venv, the runtime carries only the venv
# and the source. Torch is installed from PyTorch's CPU index first, so pip never pulls the
# multi-gigabyte CUDA build into a container that has no GPU.
#
#   docker build -t bookrag-api .
#   docker run -p 8000:8000 -e BOOKRAG_MOCK_LLM=1 bookrag-api

# ---------------------------------------------------------------- builder
FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# CPU-only torch, before anything can request the CUDA wheels.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch

COPY requirements.txt .
RUN pip install -r requirements.txt

# ---------------------------------------------------------------- runtime
FROM python:3.12-slim AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    # Cache HF models on the volume, not in the image layer.
    HF_HOME=/data/hf \
    BOOKRAG_MOCK_LLM=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 bookrag

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY --chown=bookrag:bookrag config.py pipeline.py ingest.py acquire.py app.py ./
COPY --chown=bookrag:bookrag utils/ ./utils/
COPY --chown=bookrag:bookrag server/ ./server/
COPY --chown=bookrag:bookrag downloaders/ ./downloaders/
COPY --chown=bookrag:bookrag eval/ ./eval/

RUN mkdir -p /data/hf /app/chroma_db /app/.cache && chown -R bookrag:bookrag /data /app
USER bookrag

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=5 \
    CMD curl -fsS http://localhost:8000/api/health || exit 1

CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000"]
