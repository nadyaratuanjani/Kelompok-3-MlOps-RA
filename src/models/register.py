"""Register best trained model to MLflow Model Registry with alias."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import joblib
import mlflow
from mlflow.tracking import MlflowClient

DEFAULT_MODEL_NAME = "kredit-sumatera-xgb"


def register_model(
    run_id: str,
    model_name: str = DEFAULT_MODEL_NAME,
    alias: str = "champion",
    tracking_uri: str = "sqlite:///mlflow.db",
) -> str:
    """Register model from an MLflow run and assign the given alias."""
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    model_uri = f"runs:/{run_id}/model"
    mv = mlflow.register_model(model_uri=model_uri, name=model_name)
    client.set_registered_model_alias(
        name=model_name,
        alias=alias,
        version=mv.version,
    )
    print(f"Registered {model_name} v{mv.version} with alias '@{alias}' (run_id={run_id})")
    return str(mv.version)


def main() -> None:
    parser = argparse.ArgumentParser(description="Register best model to MLflow Registry.")
    parser.add_argument("--summary-path", type=Path, default=Path("reports/best_model_summary.joblib"))
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--alias", type=str, default="champion", choices=["champion", "challenger"])
    parser.add_argument("--tracking-uri", type=str, default=None)
    args = parser.parse_args()

    if args.run_id:
        run_id = args.run_id
        tracking_uri = args.tracking_uri or os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    else:
        summary = joblib.load(args.summary_path)
        if not summary.get("passed_thresholds", False) and args.alias == "champion":
            raise ValueError("Model belum memenuhi ambang minimum promosi untuk alias @champion.")
        run_id = summary["best_run_id"]
        tracking_uri = args.tracking_uri or summary["tracking_uri"]

    register_model(
        run_id=run_id,
        model_name=args.model_name,
        alias=args.alias,
        tracking_uri=tracking_uri,
    )


if __name__ == "__main__":
    main()
