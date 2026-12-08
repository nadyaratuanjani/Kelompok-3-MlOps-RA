# Dockerfile — K4: Serving & Docker (FastAPI Credit Default Risk API)
# Author: Nadya Ratu Anjani (NIM: 123450083)

FROM python:3.11-slim

LABEL maintainer="Nadya Ratu Anjani <nadya.123450083@student.itera.ac.id>"
LABEL component="K4-Serving-Docker"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MLFLOW_TRACKING_URI="sqlite:///mlflow.db" \
    MODEL_NAME="kredit-sumatera-xgb" \
    MODEL_ALIAS="champion" \
    PREDICTION_LOG_PATH="logs/predictions.jsonl"

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

COPY api/ ./api/
COPY src/ ./src/

RUN mkdir -p /app/logs

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
