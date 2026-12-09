# Demo web: API FastAPI + frontend estático con los diez modelos congelados.
# Los pesos no van en la imagen: se montan en /weights (ver docs/guides/demo.md).
FROM python:3.11-slim

# CUDA 12.4 por defecto; para CPU usar --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu124

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/cache/huggingface \
    TORCH_HOME=/opt/cache/torch \
    WEIGHTS_DIR=/weights

WORKDIR /app

COPY apps/api/requirements.txt apps/api/requirements.txt
RUN pip install --no-cache-dir torch==2.6.0 torchvision==0.21.0 --index-url ${TORCH_INDEX} \
 && pip install --no-cache-dir -r apps/api/requirements.txt

COPY configs configs
COPY apps/api apps/api
WORKDIR /app/apps/api
RUN python -m app.warmup

COPY results/runs /app/results/runs
COPY results/studies /app/results/studies
COPY apps/web /app/apps/web

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
