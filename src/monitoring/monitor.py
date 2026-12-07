"""K6 Monitoring: Data drift (PSI, KS-test) and model performance via Evidently."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from evidently import BinaryClassification, DataDefinition, Dataset, Report
from evidently.presets import ClassificationPreset, DataDriftPreset
from scipy.stats import ks_2samp

from src.features.preprocess import (
    CATEGORICAL_COLS,
    NUMERIC_COLS,
    RESTRUKTURISASI_COL,
    TARGET_COL,
    split_features_target,
)
from src.models.register import DEFAULT_MODEL_NAME
from src.models.train import compute_metrics

MONITORED_FEATURES = NUMERIC_COLS + CATEGORICAL_COLS + RESTRUKTURISASI_COL
HISTORICAL_END_PERIODE = "2024-05"
PSI_THRESHOLD = 0.20
METRIC_DROP_THRESHOLD = 0.05


def calculate_psi(expected: pd.Series, actual: pd.Series, buckets: int = 10) -> float:
    """Calculate Population Stability Index (PSI) for numeric or categorical features."""
    if pd.api.types.is_numeric_dtype(expected):
        exp_clean = expected.dropna()
        act_clean = actual.dropna()
        bins = np.unique(np.quantile(exp_clean, np.linspace(0, 1, buckets + 1)))
        bins[0], bins[-1] = -np.inf, np.inf
        exp_pct = np.histogram(exp_clean, bins=bins)[0] / max(len(exp_clean), 1)
        act_pct = np.histogram(act_clean, bins=bins)[0] / max(len(act_clean), 1)
    else:
        exp_s = expected.fillna("tidak").astype(str).value_counts(normalize=True)
        act_s = actual.fillna("tidak").astype(str).value_counts(normalize=True)
        categories = sorted(set(exp_s.index).union(set(act_s.index)))
        exp_pct = np.array([exp_s.get(c, 0.0) for c in categories])
        act_pct = np.array([act_s.get(c, 0.0) for c in categories])

    exp_pct = np.where(exp_pct == 0, 1e-6, exp_pct)
    act_pct = np.where(act_pct == 0, 1e-6, act_pct)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def evaluate_trigger_rules(
    psi_scores: dict[str, float],
    ref_metrics: dict[str, float],
    cur_metrics: dict[str, float],
    psi_threshold: float = PSI_THRESHOLD,
    drop_threshold: float = METRIC_DROP_THRESHOLD,
) -> tuple[bool, list[str]]:
    """Check whether drift or performance degradation triggers retraining."""
    reasons: list[str] = []

    drifted_features = {k: v for k, v in psi_scores.items() if v >= psi_threshold}
    for feat, val in sorted(drifted_features.items(), key=lambda x: x[1], reverse=True):
        reasons.append(f"PSI fitur '{feat}' = {val:.4f} (>= {psi_threshold:.2f})")

    f1_drop = ref_metrics["f1"] - cur_metrics["f1"]
    if f1_drop > drop_threshold:
        reasons.append(
            f"F1-Score turun {f1_drop:.4f} (> {drop_threshold:.2f}; "
            f"{ref_metrics['f1']:.4f} -> {cur_metrics['f1']:.4f})"
        )

    recall_drop = ref_metrics["recall"] - cur_metrics["recall"]
    if recall_drop > drop_threshold:
        reasons.append(
            f"Recall turun {recall_drop:.4f} (> {drop_threshold:.2f}; "
            f"{ref_metrics['recall']:.4f} -> {cur_metrics['recall']:.4f})"
        )

    return len(reasons) > 0, reasons


def _prepare_evidently_df(
    df: pd.DataFrame,
    y_true: pd.Series,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Prepare clean DataFrame with predictions for Evidently 0.7+ evaluation."""
    out = df[MONITORED_FEATURES].copy()
    out["status_restrukturisasi"] = out["status_restrukturisasi"].fillna("tidak").astype(str)
    for col in CATEGORICAL_COLS:
        out[col] = out[col].fillna("unknown").astype(str)
    out[TARGET_COL] = y_true.astype(int).values
    out["prediction"] = (y_prob >= threshold).astype(int)
    out["prediction_proba"] = y_prob.astype(float)
    return out


def generate_evidently_report(
    ref_eval_df: pd.DataFrame,
    cur_eval_df: pd.DataFrame,
    html_path: Path,
) -> None:
    """Generate Evidently DataDrift + Classification HTML report."""
    data_def = DataDefinition(
        classification=[
            BinaryClassification(
                target=TARGET_COL,
                prediction_labels="prediction",
                prediction_probas="prediction_proba",
            )
        ],
        numerical_columns=NUMERIC_COLS,
        categorical_columns=CATEGORICAL_COLS + RESTRUKTURISASI_COL,
    )
    ref_ds = Dataset.from_pandas(ref_eval_df, data_definition=data_def)
    cur_ds = Dataset.from_pandas(cur_eval_df, data_definition=data_def)

    report = Report(metrics=[DataDriftPreset(), ClassificationPreset()])
    snapshot = report.run(current_data=cur_ds, reference_data=ref_ds)
    snapshot.save_html(str(html_path))


def run_monitoring(
    raw_csv: Path = Path("data/raw/kredit_sumatera.csv"),
    model_name: str = DEFAULT_MODEL_NAME,
    tracking_uri: str = "sqlite:///mlflow.db",
    output_dir: Path = Path("reports"),
) -> dict[str, object]:
    """Run end-to-end K6 drift and model performance monitoring."""
    if not raw_csv.exists() and Path("kredit_sumatera.csv").exists():
        raw_csv = Path("kredit_sumatera.csv")

    output_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_uri)

    df = pd.read_csv(raw_csv)
    ref_df = df[df["periode"] <= HISTORICAL_END_PERIODE].copy()
    cur_df = df[df["periode"] > HISTORICAL_END_PERIODE].copy()

    X_ref, y_ref = split_features_target(ref_df)
    X_cur, y_cur = split_features_target(cur_df)
    assert y_ref is not None and y_cur is not None

    champion_uri = f"models:/{model_name}@champion"
    model = mlflow.sklearn.load_model(champion_uri)

    ref_prob = model.predict_proba(X_ref)[:, 1]
    cur_prob = model.predict_proba(X_cur)[:, 1]

    ref_metrics = compute_metrics(y_ref, ref_prob)
    cur_metrics = compute_metrics(y_cur, cur_prob)

    psi_scores: dict[str, float] = {}
    ks_stats: dict[str, dict[str, float]] = {}
    for col in MONITORED_FEATURES:
        psi_scores[col] = round(calculate_psi(ref_df[col], cur_df[col]), 4)
        if col in NUMERIC_COLS:
            stat, pval = ks_2samp(ref_df[col].dropna(), cur_df[col].dropna())
            ks_stats[col] = {"ks_stat": round(float(stat), 4), "p_value": round(float(pval), 6)}

    trigger_retrain, reasons = evaluate_trigger_rules(psi_scores, ref_metrics, cur_metrics)

    html_path = output_dir / "drift_performance_report.html"
    ref_eval_df = _prepare_evidently_df(ref_df, y_ref, ref_prob)
    cur_eval_df = _prepare_evidently_df(cur_df, y_cur, cur_prob)
    generate_evidently_report(ref_eval_df, cur_eval_df, html_path)

    max_feat = max(psi_scores, key=lambda k: psi_scores[k])
    summary: dict[str, object] = {
        "model_uri": champion_uri,
        "reference_period": f"2022-01 to {HISTORICAL_END_PERIODE}",
        "current_period": "2024-06 to 2024-12",
        "reference_rows": len(ref_df),
        "current_rows": len(cur_df),
        "trigger_retrain": trigger_retrain,
        "trigger_reasons": reasons,
        "max_psi": {"feature": max_feat, "value": psi_scores[max_feat]},
        "psi_per_feature": psi_scores,
        "ks_test_numeric": ks_stats,
        "reference_metrics": {k: round(v, 4) for k, v in ref_metrics.items()},
        "current_metrics": {k: round(v, 4) for k, v in cur_metrics.items()},
        "report_html": str(html_path),
    }

    summary_path = output_dir / "monitoring_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== K6 MONITORING SUMMARY ===")
    print(f"Max PSI         : {max_feat} = {psi_scores[max_feat]:.4f}")
    print(f"Ref Metrics     : {summary['reference_metrics']}")
    print(f"Current Metrics : {summary['current_metrics']}")
    print(f"Trigger Retrain : {trigger_retrain}")
    for r in reasons:
        print(f"  - {r}")
    print(f"HTML Report     : {html_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run K6 drift & model performance monitoring.")
    parser.add_argument("--raw-csv", type=Path, default=Path("data/raw/kredit_sumatera.csv"))
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default=os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()

    run_monitoring(
        raw_csv=args.raw_csv,
        model_name=args.model_name,
        tracking_uri=args.tracking_uri,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()