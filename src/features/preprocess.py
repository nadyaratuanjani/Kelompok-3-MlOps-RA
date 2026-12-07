"""Leakage-free feature preprocessing for Kredit Sumatera dataset."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

TARGET_COL = "gagal_bayar"
DROP_COLS = ["pengajuan_id", "tanggal_pengajuan", "periode"]

NUMERIC_COLS = [
    "usia",
    "tanggungan",
    "lama_usaha_tahun",
    "penghasilan_bulanan",
    "ragam_penghasilan",
    "plafon_diajukan",
    "tenor_bulan",
    "bunga_tahunan",
    "angsuran_bulanan",
    "rata_saldo_90h",
    "jumlah_tunggakan_12b",
]

CATEGORICAL_COLS = ["segmen", "wilayah", "kanal"]
RESTRUKTURISASI_COL = ["status_restrukturisasi"]


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Build an unfitted ColumnTransformer for credit default features.

    Missing value handling:
    - Numeric columns (`lama_usaha_tahun`, `rata_saldo_90h`, etc.): median imputation.
    - `status_restrukturisasi`: constant 'tidak' imputation, encoded as 0 ('tidak') / 1 ('ya').
    - Categorical columns (`segmen`, `wilayah`, `kanal`): most-frequent imputation + one-hot encoding.
    """
    num_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(steps=num_steps)

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    restrukturisasi_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="tidak")),
            (
                "encoder",
                OrdinalEncoder(
                    categories=[["tidak", "ya"]],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_COLS),
            ("cat", categorical_pipeline, CATEGORICAL_COLS),
            ("restruk", restrukturisasi_pipeline, RESTRUKTURISASI_COL),
        ],
        remainder="drop",
    )


def split_features_target(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series | None]:
    """Separate input features and target column without mutating the input DataFrame."""
    y = df[TARGET_COL].astype(int) if TARGET_COL in df.columns else None
    cols_to_drop = [c for c in [*DROP_COLS, TARGET_COL] if c in df.columns]
    X = df.drop(columns=cols_to_drop)
    return X, y
