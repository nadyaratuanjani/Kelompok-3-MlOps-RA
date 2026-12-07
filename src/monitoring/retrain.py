"""K7 Re-development: Retrain v2 on new batch, compare v1 vs v2, and promote @champion."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.features.preprocess import build_preprocessor, split_features_target
from src.models.register import DEFAULT_MODEL_NAME
from src.models.train import (
    EXPERIMENT_NAME,
    MIN_F1,
    MIN_RECALL,
    MIN_ROC_AUC,
    RANDOM_STATE,
    compute_metrics,
    get_data_version,
    get_git_commit,
    log_evaluation_plots,
)

RETRAIN_END_PERIODE = "2024-10"


def should_promote_challenger(
    v1_metrics: dict[str, float],
    v2_metrics: dict[str, float],
) -> tuple[bool, list[str]]:
    """Evaluate K7 promotion gate: minimum thresholds AND v2 >= v1 on F1 & Recall."""
    checks: list[str] = []
    passed = True

    if v2_metrics["recall"] < MIN_RECALL:
        passed = False
        checks.append(f"Recall v2 ({v2_metrics['recall']:.4f}) < ambang {MIN_RECALL}")
    if v2_metrics["f1"] < MIN_F1:
        passed = False
        checks.append(f"F1 v2 ({v2_metrics['f1']:.4f}) < ambang {MIN_F1}")
    if v2_metrics["roc_auc"] < MIN_ROC_AUC:
        passed = False
        checks.append(f"ROC-AUC v2 ({v2_metrics['roc_auc']:.4f}) < ambang {MIN_ROC_AUC}")
    if v2_metrics["f1"] < v1_metrics["f1"]:
        passed = False
        checks.append(f"F1 v2 ({v2_metrics['f1']:.4f}) < F1 v1 ({v1_metrics['f1']:.4f})")
    if v2_metrics["recall"] < v1_metrics["recall"]:
        passed = False
        checks.append(
            f"Recall v2 ({v2_metrics['recall']:.4f}) < Recall v1 ({v1_metrics['recall']:.4f})"
        )

    if passed:
        checks.append(
            "Lolos ambang minimum (Recall>=0.65, F1>=0.50, ROC-AUC>=0.75) "
            "serta F1 v2 >= v1 dan Recall v2 >= v1."
        )
    return passed, checks


def _select_best_xgb_params(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    pos_weight: float,
) -> dict[str, object]:
    """Select optimal scale_pos_weight via internal validation split without touching eval set."""
    X_sub_tr, X_sub_val, y_sub_tr, y_sub_val = train_test_split(
        X_train,
        y_train,
        test_size=0.15,
        stratify=y_train,
        random_state=RANDOM_STATE,
    )

    best_params: dict[str, object] = {
        "n_estimators": 240,
        "max_depth": 5,
        "learning_rate": 0.06,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "min_child_weight": 3,
        "scale_pos_weight": round(pos_weight * 0.65, 2),
    }
    best_score = -1.0

    for mult in (0.55, 0.65, 0.75, 0.85, 1.0):
        cand_params = {**best_params, "scale_pos_weight": round(pos_weight * mult, 2)}
        pipe = Pipeline(
            steps=[
                ("preprocess", build_preprocessor(scale_numeric=False)),
                (
                    "model",
                    XGBClassifier(
                        **cand_params,
                        eval_metric="logloss",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        pipe.fit(X_sub_tr, y_sub_tr.to_numpy())
        val_m = compute_metrics(y_sub_val, pipe.predict_proba(X_sub_val)[:, 1])
        score = val_m["f1"] if val_m["recall"] >= MIN_RECALL else val_m["f1"] - 0.5
        if score > best_score:
            best_score = score
            best_params = cand_params

    return best_params


def run_retraining(
    raw_csv: Path = Path("data/raw/kredit_sumatera.csv"),
    summary_path: Path = Path("reports/monitoring_summary.json"),
    model_name: str = DEFAULT_MODEL_NAME,
    tracking_uri: str = "sqlite:///mlflow.db",
    output_dir: Path = Path("reports"),
    force: bool = False,
) -> dict[str, object]:
    """Train v2 challenger on expanded data, compare with v1 champion, and promote if valid."""
    if not raw_csv.exists() and Path("kredit_sumatera.csv").exists():
        raw_csv = Path("kredit_sumatera.csv")

    trigger_reasons: list[str] = []
    if summary_path.exists():
        mon_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        trigger_reasons = list(mon_summary.get("trigger_reasons", []))
        if not mon_summary.get("trigger_retrain", False) and not force:
            print("Monitoring tidak memicu retraining. Gunakan --force untuk menjalankan manual.")
            return {"status": "SKIPPED"}

    output_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=tracking_uri)

    df = pd.read_csv(raw_csv)
    # Temporal split: 2022-01..2024-10 untuk latih v2; 2024-11..2024-12 untuk evaluasi adil v1 vs v2
    train_new_df = df[df["periode"] <= RETRAIN_END_PERIODE].copy()
    eval_new_df = df[df["periode"] > RETRAIN_END_PERIODE].copy()

    X_train, y_train = split_features_target(train_new_df)
    X_eval, y_eval = split_features_target(eval_new_df)
    assert y_train is not None and y_eval is not None

    pos_count = int((y_train == 1).sum())
    neg_count = int((y_train == 0).sum())
    pos_weight = round(neg_count / max(pos_count, 1), 2)

    xgb_params = _select_best_xgb_params(X_train, y_train, pos_weight)
    pipe_v2 = Pipeline(
        steps=[
            ("preprocess", build_preprocessor(scale_numeric=False)),
            (
                "model",
                XGBClassifier(
                    **xgb_params,
                    eval_metric="logloss",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    data_version = get_data_version(raw_csv)
    git_commit = get_git_commit()

    with mlflow.start_run(run_name="xgboost_retrain_v2") as run:
        pipe_v2.fit(X_train, y_train.to_numpy())

        train_prob = pipe_v2.predict_proba(X_train)[:, 1]
        eval_prob_v2 = pipe_v2.predict_proba(X_eval)[:, 1]
        train_m = compute_metrics(y_train, train_prob)
        v2_metrics = compute_metrics(y_eval, eval_prob_v2)

        mlflow.set_tags(
            {
                "model_family": "xgboost",
                "stage": "retraining_k7",
                "data_version": data_version,
                "git_commit": git_commit,
            }
        )
        mlflow.log_params(
            {
                "algorithm": "xgboost",
                "train_period": f"2022-01_to_{RETRAIN_END_PERIODE}",
                "eval_period": "2024-11_to_2024-12",
                "trigger_reasons": "; ".join(trigger_reasons) if trigger_reasons else "manual",
                **xgb_params,
            }
        )
        mlflow.log_metrics({f"train_{k}": v for k, v in train_m.items()})
        mlflow.log_metrics({f"eval_{k}": v for k, v in v2_metrics.items()})
        log_evaluation_plots(y_eval, eval_prob_v2, "XGBoost v2 (Retrained)")

        mlflow.sklearn.log_model(pipe_v2, name="model", serialization_format="cloudpickle")
        v2_run_id = run.info.run_id

    # Daftarkan v2 ke Registry dengan alias @challenger
    mv_v2 = mlflow.register_model(model_uri=f"runs:/{v2_run_id}/model", name=model_name)
    v2_version = str(mv_v2.version)
    client.set_registered_model_alias(model_name, "challenger", v2_version)

    # Evaluasi v1 (@champion) vs v2 (@challenger) pada eval_new_df yang sama
    champ_mv = client.get_model_version_by_alias(model_name, "champion")
    v1_version = str(champ_mv.version)
    v1_run_id = str(champ_mv.run_id)

    v1_model = mlflow.sklearn.load_model(f"models:/{model_name}@champion")
    v2_model = mlflow.sklearn.load_model(f"models:/{model_name}@challenger")

    v1_metrics = compute_metrics(y_eval, v1_model.predict_proba(X_eval)[:, 1])
    v2_metrics = compute_metrics(y_eval, v2_model.predict_proba(X_eval)[:, 1])

    promoted, reasons = should_promote_challenger(v1_metrics, v2_metrics)
    if promoted:
        client.set_registered_model_alias(model_name, "previous", v1_version)
        client.set_registered_model_alias(model_name, "champion", v2_version)
        client.delete_registered_model_alias(model_name, "challenger")
        decision = "PROMOTED_TO_CHAMPION"
    else:
        decision = "REJECTED_KEEP_V1"

    result: dict[str, object] = {
        "model_name": model_name,
        "decision": decision,
        "reasons": reasons,
        "eval_period": "2024-11 to 2024-12",
        "eval_rows": len(eval_new_df),
        "v1": {
            "version": v1_version,
            "run_id": v1_run_id,
            "alias": "previous" if promoted else "champion",
            "metrics": {k: round(v, 4) for k, v in v1_metrics.items()},
        },
        "v2": {
            "version": v2_version,
            "run_id": v2_run_id,
            "alias": "champion" if promoted else "challenger",
            "metrics": {k: round(v, 4) for k, v in v2_metrics.items()},
        },
    }

    json_path = output_dir / "v1_vs_v2_comparison.json"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    md_table = (
        "| Versi Model | Registry Version & Alias | Periode Data Latih | Recall (Kelas 1) | "
        "F1-Score | ROC-AUC | Status | Run ID MLflow |\n"
        "| :--- | :--- | :--- | :---: | :---: | :---: | :--- | :--- |\n"
        f"| **v1 (Baseline Prod)** | v{v1_version} (`@{'previous' if promoted else 'champion'}`) | "
        f"`2022-01` s.d. `2024-05` | {v1_metrics['recall']:.4f} | {v1_metrics['f1']:.4f} | "
        f"{v1_metrics['roc_auc']:.4f} | {'Digantikan' if promoted else 'Aktif'} | `{v1_run_id}` |\n"
        f"| **v2 (Retrained)** | v{v2_version} (`@{'champion' if promoted else 'challenger'}`) | "
        f"`2022-01` s.d. `{RETRAIN_END_PERIODE}` | {v2_metrics['recall']:.4f} | "
        f"{v2_metrics['f1']:.4f} | {v2_metrics['roc_auc']:.4f} | **{decision}** | `{v2_run_id}` |\n"
    )
    md_path = output_dir / "v1_vs_v2_comparison.md"
    md_path.write_text(md_table, encoding="utf-8")

    print("\n=== K7 PERBANDINGAN V1 VS V2 ===")
    print(md_table)
    print(f"Keputusan: {decision} -> {reasons[0]}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run K7 retraining and model promotion.")
    parser.add_argument("--raw-csv", type=Path, default=Path("data/raw/kredit_sumatera.csv"))
    parser.add_argument("--summary-path", type=Path, default=Path("reports/monitoring_summary.json"))
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default=os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    parser.add_argument("--force", action="store_true", help="Force retraining regardless of trigger.")
    args = parser.parse_args()

    run_retraining(
        raw_csv=args.raw_csv,
        summary_path=args.summary_path,
        model_name=args.model_name,
        tracking_uri=args.tracking_uri,
        output_dir=args.output_dir,
        force=args.force,
    )


if __name__ == "__main__":
    main()