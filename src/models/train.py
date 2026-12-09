"""Train, tune, and track credit default models with MLflow and Optuna."""

from __future__ import annotations

from lightgbm import LGBMClassifier  # Import before mlflow to avoid Windows OpenMP DLL conflict
import argparse
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.features.preprocess import build_preprocessor, split_features_target

EXPERIMENT_NAME = "kredit-sumatera-default"
RANDOM_STATE = 42
HISTORICAL_END_PERIODE = "2024-05"

# Promotion thresholds from M1 proposal
MIN_RECALL = 0.65
MIN_F1 = 0.50
MIN_ROC_AUC = 0.75


def get_git_commit() -> str:
    """Return short git commit hash or 'local' when unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or "local"
    except Exception:
        return "local"


def get_data_version(raw_path: Path) -> str:
    """Read DVC md5 from data/raw.dvc if present, else compute file sha256 prefix."""
    dvc_file = Path("data/raw.dvc")
    if dvc_file.exists():
        for line in dvc_file.read_text(encoding="utf-8").splitlines():
            if "md5:" in line:
                return line.split("md5:", 1)[1].strip()
    if raw_path.exists():
        digest = hashlib.sha256(raw_path.read_bytes()).hexdigest()[:12]
        return f"sha256:{digest}"
    return "unknown"


def load_splits(
    processed_dir: Path,
    raw_csv: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load pre-split CSVs if available; otherwise perform deterministic temporal + stratified split."""
    train_p = processed_dir / "train.csv"
    val_p = processed_dir / "val.csv"
    test_p = processed_dir / "test.csv"

    if train_p.exists() and val_p.exists() and test_p.exists():
        return pd.read_csv(train_p), pd.read_csv(val_p), pd.read_csv(test_p)

    if not raw_csv.exists() and Path("kredit_sumatera.csv").exists():
        raw_csv = Path("kredit_sumatera.csv")
    df = pd.read_csv(raw_csv)
    hist = df[df["periode"] <= HISTORICAL_END_PERIODE].copy()
    train_df, temp_df = train_test_split(
        hist,
        test_size=0.30,
        stratify=hist["gagal_bayar"],
        random_state=RANDOM_STATE,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["gagal_bayar"],
        random_state=RANDOM_STATE,
    )
    return train_df, val_df, test_df


def compute_metrics(y_true: pd.Series, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Compute binary classification metrics prioritizing Recall, F1, and ROC-AUC."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }


def log_evaluation_plots(y_true: pd.Series, y_prob: np.ndarray, title_prefix: str) -> None:
    """Log confusion matrix and ROC/PR curve artifacts to the active MLflow run."""
    y_pred = (y_prob >= 0.5).astype(int)
    with tempfile.TemporaryDirectory() as tmpdir:
        cm_path = Path(tmpdir) / "confusion_matrix.png"
        fig, ax = plt.subplots(figsize=(4.5, 4))
        ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=ax, colorbar=False)
        ax.set_title(f"{title_prefix} - Confusion Matrix (Val)")
        fig.tight_layout()
        fig.savefig(cm_path, dpi=150)
        plt.close(fig)
        mlflow.log_artifact(str(cm_path), artifact_path="plots")

        curve_path = Path(tmpdir) / "roc_pr_curve.png"
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        RocCurveDisplay.from_predictions(y_true, y_prob, ax=axes[0])
        axes[0].set_title("ROC Curve (Val)")
        PrecisionRecallDisplay.from_predictions(y_true, y_prob, ax=axes[1])
        axes[1].set_title("PR Curve (Val)")
        fig.tight_layout()
        fig.savefig(curve_path, dpi=150)
        plt.close(fig)
        mlflow.log_artifact(str(curve_path), artifact_path="plots")


def log_single_run(
    run_name: str,
    model_family: str,
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    params: dict[str, object],
    data_version: str,
    git_commit: str,
    nested: bool = False,
) -> tuple[str, dict[str, float]]:
    """Fit pipeline, evaluate on train & val, and log everything to MLflow."""
    with mlflow.start_run(run_name=run_name, nested=nested) as run:
        pipeline.fit(X_train, np.asarray(y_train))

        train_prob = pipeline.predict_proba(X_train)[:, 1]
        val_prob = pipeline.predict_proba(X_val)[:, 1]
        train_m = compute_metrics(y_train, train_prob)
        val_m = compute_metrics(y_val, val_prob)

        mlflow.set_tags(
            {
                "model_family": model_family,
                "data_version": data_version,
                "git_commit": git_commit,
            }
        )
        mlflow.log_params({**params, "random_state": RANDOM_STATE})
        mlflow.log_metrics({f"train_{k}": v for k, v in train_m.items()})
        mlflow.log_metrics({f"val_{k}": v for k, v in val_m.items()})

        log_evaluation_plots(y_val, val_prob, run_name)
        mlflow.sklearn.log_model(pipeline, name="model", serialization_format="cloudpickle")

        return run.info.run_id, val_m


def run_optuna_xgb(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    pos_weight: float,
    data_version: str,
    git_commit: str,
    n_trials: int = 8,
) -> tuple[str, dict[str, float], dict[str, object]]:
    """Tune XGBoost hyperparameters with Optuna using MLflow nested runs."""
    from xgboost import XGBClassifier

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    best_run_id = ""
    best_metrics: dict[str, float] = {}
    best_params: dict[str, object] = {}
    best_score = -1.0

    with mlflow.start_run(run_name="xgboost_optuna_tuning") as parent_run:
        mlflow.set_tags(
            {
                "model_family": "xgboost",
                "tuning": "optuna",
                "data_version": data_version,
                "git_commit": git_commit,
            }
        )

        def objective(trial: optuna.Trial) -> float:
            nonlocal best_run_id, best_metrics, best_params, best_score
            xgb_params = {
                "n_estimators": trial.suggest_int("n_estimators", 120, 320, step=50),
                "max_depth": trial.suggest_int("max_depth", 3, 7),
                "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.20, log=True),
                "subsample": trial.suggest_float("subsample", 0.7, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 7),
                "scale_pos_weight": trial.suggest_float("scale_pos_weight", pos_weight * 0.9, pos_weight * 1.5),
            }
            pipe = Pipeline(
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
            run_id, val_m = log_single_run(
                run_name=f"xgb_trial_{trial.number:02d}",
                model_family="xgboost",
                pipeline=pipe,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                params={"algorithm": "xgboost", **xgb_params},
                data_version=data_version,
                git_commit=git_commit,
                nested=True,
            )
            score = 0.5 * val_m["f1"] + 0.5 * val_m["roc_auc"]
            if val_m["recall"] < MIN_RECALL:
                score -= (MIN_RECALL - val_m["recall"])
            if score > best_score:
                best_score = score
                best_run_id = run_id
                best_metrics = val_m
                best_params = xgb_params
            return score

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        )
        study.optimize(objective, n_trials=n_trials)

        mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
        mlflow.log_metrics({f"best_val_{k}": v for k, v in best_metrics.items()})
        mlflow.set_tag("best_child_run_id", best_run_id)
        mlflow.set_tag("parent_run_id", parent_run.info.run_id)

    return best_run_id, best_metrics, best_params


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and track Kredit Sumatera models.")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--raw-csv", type=Path, default=Path("data/raw/kredit_sumatera.csv"))
    parser.add_argument("--tracking-uri", type=str, default=os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    parser.add_argument("--n-trials", type=int, default=8)
    parser.add_argument("--output-best", type=Path, default=Path("reports/best_model_summary.joblib"))
    args = parser.parse_args()

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    train_df, val_df, test_df = load_splits(args.processed_dir, args.raw_csv)
    X_train, y_train = split_features_target(train_df)
    X_val, y_val = split_features_target(val_df)
    X_test, y_test = split_features_target(test_df)

    pos_count = int((y_train == 1).sum())
    neg_count = int((y_train == 0).sum())
    pos_weight = round(neg_count / max(pos_count, 1), 2)

    data_version = get_data_version(args.raw_csv)
    git_commit = get_git_commit()

    pre_xgb_candidates: list[tuple[str, str, Pipeline, dict[str, object]]] = [
        (
            "lightgbm_baseline",
            "lightgbm",
            Pipeline(
                steps=[
                    ("preprocess", build_preprocessor(scale_numeric=False)),
                    (
                        "model",
                        LGBMClassifier(
                            n_estimators=200,
                            learning_rate=0.08,
                            scale_pos_weight=pos_weight,
                            random_state=RANDOM_STATE,
                            n_jobs=1,
                            verbose=-1,
                        ),
                    ),
                ]
            ),
            {"algorithm": "lightgbm", "n_estimators": 200, "learning_rate": 0.08, "scale_pos_weight": pos_weight},
        ),
        (
            "baseline_logistic_regression",
            "logistic_regression",
            Pipeline(
                steps=[
                    ("preprocess", build_preprocessor(scale_numeric=True)),
                    (
                        "model",
                        LogisticRegression(
                            class_weight="balanced",
                            max_iter=1000,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            {"algorithm": "logistic_regression", "class_weight": "balanced"},
        ),
        (
            "random_forest_balanced",
            "random_forest",
            Pipeline(
                steps=[
                    ("preprocess", build_preprocessor(scale_numeric=False)),
                    (
                        "model",
                        RandomForestClassifier(
                            n_estimators=200,
                            max_depth=10,
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            {"algorithm": "random_forest", "n_estimators": 200, "max_depth": 10, "class_weight": "balanced"},
        ),
    ]

    results: list[dict[str, object]] = []
    for run_name, family, pipe, params in pre_xgb_candidates:
        run_id, val_m = log_single_run(
            run_name=run_name,
            model_family=family,
            pipeline=pipe,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            params=params,
            data_version=data_version,
            git_commit=git_commit,
        )
        results.append({"run_name": run_name, "run_id": run_id, **val_m})

    # Import XGBoost after LightGBM completes to avoid Windows OpenMP DLL conflict
    from xgboost import XGBClassifier

    xgb_pipe = Pipeline(
        steps=[
            ("preprocess", build_preprocessor(scale_numeric=False)),
            (
                "model",
                XGBClassifier(
                    n_estimators=200,
                    max_depth=5,
                    learning_rate=0.08,
                    scale_pos_weight=pos_weight,
                    eval_metric="logloss",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    xgb_run_id, xgb_val_m = log_single_run(
        run_name="xgboost_baseline",
        model_family="xgboost",
        pipeline=xgb_pipe,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        params={"algorithm": "xgboost", "n_estimators": 200, "max_depth": 5, "learning_rate": 0.08, "scale_pos_weight": pos_weight},
        data_version=data_version,
        git_commit=git_commit,
    )
    results.append({"run_name": "xgboost_baseline", "run_id": xgb_run_id, **xgb_val_m})

    best_xgb_run_id, best_xgb_val, _ = run_optuna_xgb(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        pos_weight=pos_weight,
        data_version=data_version,
        git_commit=git_commit,
        n_trials=args.n_trials,
    )
    results.append({"run_name": "xgboost_optuna_best", "run_id": best_xgb_run_id, **best_xgb_val})

    summary_df = pd.DataFrame(results)
    summary_df["meets_min_recall"] = summary_df["recall"] >= MIN_RECALL
    summary_df = summary_df.sort_values(by=["meets_min_recall", "f1", "roc_auc"], ascending=False)
    print("\n=== Validation Comparison ===")
    print(summary_df.drop(columns=["meets_min_recall"]).to_string(index=False))

    best_row = summary_df.iloc[0]
    best_run_id = str(best_row["run_id"])
    best_pipe = mlflow.sklearn.load_model(f"runs:/{best_run_id}/model")
    test_prob = best_pipe.predict_proba(X_test)[:, 1]
    test_metrics = compute_metrics(y_test, test_prob)

    passed = (
        test_metrics["recall"] >= MIN_RECALL
        and test_metrics["f1"] >= MIN_F1
        and test_metrics["roc_auc"] >= MIN_ROC_AUC
    )
    print(f"\nBest Run: {best_row['run_name']} ({best_run_id})")
    print(f"Test Metrics: {test_metrics}")
    print(f"Passes Promotion Thresholds (Recall>={MIN_RECALL}, F1>={MIN_F1}, ROC-AUC>={MIN_ROC_AUC}): {passed}")

    args.output_best.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "best_run_id": best_run_id,
            "best_run_name": str(best_row["run_name"]),
            "val_metrics": best_row.to_dict(),
            "test_metrics": test_metrics,
            "passed_thresholds": passed,
            "tracking_uri": args.tracking_uri,
        },
        args.output_best,
    )


if __name__ == "__main__":
    main()
