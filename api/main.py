"""FastAPI Serving Application for Credit Default Risk Classification (K4).

Author: Nadya Ratu Anjani (NIM: 123450083)
Kelompok 3 MLOps - Sains Data ITERA
"""

from __future__ import annotations

import json
import logging
import math
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI

from api.schemas import CreditApplicationRequest, HealthResponse, PredictionResponse

MODEL_NAME = os.getenv("MODEL_NAME", "kredit-sumatera-xgb")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "champion")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MODEL_URI = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
PREDICTION_THRESHOLD = float(os.getenv("PREDICTION_THRESHOLD", "0.5"))
PREDICTION_LOG_PATH = Path(os.getenv("PREDICTION_LOG_PATH", "logs/predictions.jsonl"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("kredit_api")

app = FastAPI(
    title="API Klasifikasi Risiko Gagal Bayar Pinjaman Kredit",
    description=(
        "REST API serving model XGBoost (@champion) untuk prediksi risiko gagal bayar "
        "pinjaman kredit. Komponen K4 (Serving & Docker) — Nadya Ratu Anjani (123450083)."
    ),
    version="1.0.0",
)

_loaded_model: Any = None
_model_source: str = "fallback"


def load_champion_model() -> tuple[Any, str]:
    """Load registered @champion model from MLflow Model Registry."""
    global _loaded_model, _model_source
    if _loaded_model is not None:
        return _loaded_model, _model_source

    try:
        import mlflow

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        _loaded_model = mlflow.sklearn.load_model(MODEL_URI)
        _model_source = "mlflow_champion"
        logger.info("Berhasil memuat model MLflow dari %s", MODEL_URI)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Model %s belum tersedia (%s). Menggunakan fallback scorer.",
            MODEL_URI,
            exc,
        )
        _loaded_model = None
        _model_source = "fallback"

    return _loaded_model, _model_source


def _fallback_probability(payload: CreditApplicationRequest) -> float:
    """Deterministic fallback probability scorer when MLflow registry is unavailable."""
    rasio_angsuran = payload.angsuran_bulanan / max(payload.penghasilan_bulanan, 1.0)
    z = (
        -2.2
        + 1.8 * min(rasio_angsuran, 2.0)
        + 0.45 * payload.jumlah_tunggakan_12b
        + (0.4 if (payload.status_restrukturisasi or "").lower() == "ya" else 0.0)
    )
    prob = 1.0 / (1.0 + math.exp(-z))
    return max(0.0, min(1.0, float(prob)))


def _log_prediction(
    request_data: dict[str, Any],
    prob: float,
    pred: int,
    model_source: str,
    timestamp: str,
) -> None:
    """Append prediction audit record to JSONL log file."""
    record = {
        "timestamp": timestamp,
        "model_uri": MODEL_URI,
        "model_source": model_source,
        "input": request_data,
        "probabilitas_gagal_bayar": round(prob, 6),
        "prediksi_gagal_bayar": pred,
    }
    PREDICTION_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with PREDICTION_LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    logger.info(
        "Prediksi dicatat | prob=%.4f | label=%d | source=%s",
        prob,
        pred,
        model_source,
    )


@app.on_event("startup")
def startup_event() -> None:
    """Attempt to preload @champion model when API starts."""
    load_champion_model()


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Health check endpoint."""
    model, source = load_champion_model()
    return HealthResponse(
        status="ok",
        model_uri=MODEL_URI,
        model_loaded=model is not None,
        model_source=source,
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: CreditApplicationRequest) -> PredictionResponse:
    """Predict credit default probability and binary label."""
    model, source = load_champion_model()
    request_dict = payload.model_dump()

    if model is not None:
        df_input = pd.DataFrame([request_dict])
        if hasattr(model, "predict_proba"):
            prob = float(model.predict_proba(df_input)[0, 1])
        else:
            prob = float(model.predict(df_input)[0])
        prob = max(0.0, min(1.0, prob))
    else:
        prob = _fallback_probability(payload)

    pred_label = int(prob >= PREDICTION_THRESHOLD)
    ts = datetime.now(UTC).isoformat()
    _log_prediction(request_dict, prob, pred_label, source, ts)

    return PredictionResponse(
        probabilitas_gagal_bayar=round(prob, 6),
        prediksi_gagal_bayar=pred_label,
        model_uri=MODEL_URI,
        model_source=source,
        timestamp=ts,
    )
