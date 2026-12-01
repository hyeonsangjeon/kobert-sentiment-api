# Stage 1: Export & INT8-quantize KoBERT ONNX model natively on the build host
# ($BUILDPLATFORM avoids slow QEMU emulation during torch.onnx.export while
# producing an architecture-independent .onnx artifact for both amd64 & arm64).
FROM --platform=$BUILDPLATFORM python:3.11-slim AS exporter

ARG PREBAKE_MODEL=1
ARG MODEL_REPO=HyeonSang/kobert-sentiment

WORKDIR /build

RUN if [ "$PREBAKE_MODEL" = "1" ]; then \
      pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        "torch>=2.3.0" \
        "transformers>=4.40.0,<5.0" \
        "h5py>=3.10.0" \
        "onnx>=1.16.0" \
        "onnxscript>=0.1.0" \
        "onnxruntime>=1.19.0" \
        "sentencepiece>=0.2.0" \
        "huggingface-hub>=0.24.0" \
        "numpy>=1.26.0,<3.0"; \
    fi

COPY tokenizer.py backends.py model.py ./
COPY scripts/export_onnx.py ./scripts/export_onnx.py

RUN mkdir -p /artifacts && \
    if [ "$PREBAKE_MODEL" = "1" ]; then \
      PYTHONPATH=/build python scripts/export_onnx.py \
        --model-repo "$MODEL_REPO" \
        --precision int8 \
        --output-dir /artifacts \
        --verify; \
    fi

# Stage 2: Lightweight non-root ONNX INT8 runtime (no torch / tensorflow / transformers)
FROM python:3.11-slim AS runtime

LABEL org.opencontainers.image.title="kobert-sentiment-api" \
      org.opencontainers.image.description="Local Korean sentiment & tone classifier powered by KoBERT ONNX INT8, FastAPI, and stdio MCP" \
      org.opencontainers.image.licenses="MIT"

RUN useradd --create-home --uid 1000 appuser

WORKDIR /app

COPY --chown=appuser:appuser requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --from=exporter --chown=appuser:appuser /artifacts /app/models
COPY --chown=appuser:appuser app.py model.py backends.py schemas.py tokenizer.py mcp_server.py ./
COPY --chown=appuser:appuser static ./static

RUN mkdir -p /app/models && chown appuser:appuser /app /app/models

USER appuser

ENV PYTHONUNBUFFERED=1 \
    INFERENCE_BACKEND=onnx-int8 \
    MODEL_DIR=/app/models \
    MODEL_REPO=HyeonSang/kobert-sentiment \
    PORT=5000

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=3)" || exit 1

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "5000"]