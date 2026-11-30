FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # Gradio must listen on all interfaces to be reachable from outside the container
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    GRADIO_ANALYTICS_ENABLED=False \
    # Downloaded models live here; mount a volume so they survive restarts
    HF_HOME=/cache/huggingface \
    IN_DOCKER=1

WORKDIR /app

# CPU-only PyTorch keeps the image ~2 GB smaller than the default CUDA build.
COPY requirements.txt .
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt

RUN useradd --create-home appuser \
 && mkdir -p /cache/huggingface \
 && chown -R appuser /cache /app

COPY --chown=appuser *.py ./
COPY --chown=appuser examples/ examples/

USER appuser
EXPOSE 7860

CMD ["python", "app.py"]
