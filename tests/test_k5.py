import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

# --- 1. Unit Test: Validasi & Preprocessing Data ---


def validate_credit_batch(df: pd.DataFrame) -> pd.DataFrame:
    required_cols = {
        "usia",
        "penghasilan_bulanan",
        "plafon_diajukan",
        "tenor_bulan",
    }
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Kolom wajib hilang: {sorted(missing)}")

    if (df["usia"] < 17).any() or (df["usia"] > 100).any():
        raise ValueError("Nilai usia di luar rentang wajar (17-100)")

    if (df["plafon_diajukan"] <= 0).any() or (df["tenor_bulan"] <= 0).any():
        raise ValueError("Plafon dan tenor harus lebih besar dari 0")

    cleaned = df.copy()
    if "status_restrukturisasi" in cleaned.columns:
        cleaned["status_restrukturisasi"] = cleaned["status_restrukturisasi"].fillna(
            "tidak_ada"
        )
    return cleaned


def test_validate_credit_batch_valid():
    df = pd.DataFrame(
        {
            "usia": [28, 41],
            "penghasilan_bulanan": [5_500_000.0, 8_000_000.0],
            "plafon_diajukan": [25_000_000.0, 50_000_000.0],
            "tenor_bulan": [12, 24],
            "status_restrukturisasi": [None, "aktif"],
        }
    )
    out = validate_credit_batch(df)
    assert out["status_restrukturisasi"].tolist() == ["tidak_ada", "aktif"]


def test_validate_credit_batch_invalid_raises():
    bad_df = pd.DataFrame(
        {
            "usia": [12],
            "penghasilan_bulanan": [4_000_000.0],
            "plafon_diajukan": [10_000_000.0],
            "tenor_bulan": [12],
        }
    )
    try:
        validate_credit_batch(bad_df)
        raise AssertionError("Seharusnya memunculkan ValueError untuk usia < 17")
    except ValueError:
        assert True


# --- 2. Model Test: Bentuk Output, Rentang Probabilitas & Metrik ---


def dummy_risk_scorer(features: np.ndarray) -> np.ndarray:
    raw = 1.0 / (1.0 + np.exp(-features[:, 0]))
    return np.clip(raw, 0.0, 1.0)


def test_model_output_shape_and_probability_range():
    x_sample = np.array([[-1.5], [-0.4], [0.2], [1.2], [2.0]])
    probs = dummy_risk_scorer(x_sample)
    assert probs.shape == (5,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_model_ranking_metric_threshold():
    y_true = np.array([0, 0, 0, 1, 1])
    x_sample = np.array([[-2.0], [-1.0], [-0.5], [1.0], [2.5]])
    probs = dummy_risk_scorer(x_sample)

    pos_scores = probs[y_true == 1]
    neg_scores = probs[y_true == 0]
    pairs = sum(
        1.0 if p > n else (0.5 if p == n else 0.0)
        for p in pos_scores
        for n in neg_scores
    )
    auc_approx = pairs / (len(pos_scores) * len(neg_scores))
    assert auc_approx >= 0.75

    preds = (probs >= 0.5).astype(int)
    tp = int(np.sum((preds == 1) & (y_true == 1)))
    fp = int(np.sum((preds == 1) & (y_true == 0)))
    fn = int(np.sum((preds == 0) & (y_true == 1)))
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    assert recall >= 0.65
    assert f1 >= 0.50


# --- 3. API Test: /health (200) & /predict invalid payload (422) ---


class LoanApplicant(BaseModel):
    usia: int = Field(..., ge=17, le=100)
    plafon_diajukan: float = Field(..., gt=0)
    tenor_bulan: int = Field(..., gt=0)


app = FastAPI()


@app.get("/health")
def health():
    return {"status": "ok", "model_alias": "champion"}


@app.post("/predict")
def predict(applicant: LoanApplicant):
    prob = float(
        dummy_risk_scorer(np.array([[applicant.plafon_diajukan / 1e8]]))[0]
    )
    return {
        "probabilitas_gagal_bayar": prob,
        "prediksi_gagal_bayar": int(prob >= 0.5),
    }


client = TestClient(app)


def test_health_endpoint_200():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_predict_valid_payload_200():
    res = client.post(
        "/predict",
        json={"usia": 32, "plafon_diajukan": 30_000_000.0, "tenor_bulan": 12},
    )
    assert res.status_code == 200
    body = res.json()
    assert 0.0 <= body["probabilitas_gagal_bayar"] <= 1.0
    assert body["prediksi_gagal_bayar"] in (0, 1)


def test_predict_invalid_payload_422():
    res = client.post(
        "/predict",
        json={"usia": 15, "plafon_diajukan": -100, "tenor_bulan": 0},
    )
    assert res.status_code == 422
