"""Unit tests for leakage-free preprocessing in src/features/preprocess.py."""

import numpy as np
import pandas as pd
import pytest

sklearn = pytest.importorskip("sklearn")

from src.features.preprocess import (
    TARGET_COL,
    build_preprocessor,
    split_features_target,
)


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "pengajuan_id": ["2022-01-001", "2022-01-002", "2022-01-003"],
            "tanggal_pengajuan": ["2022-01-01", "2022-01-02", "2022-01-03"],
            "periode": ["2022-01", "2022-01", "2022-01"],
            "segmen": ["wiraswasta", "petani", "pegawai_tetap"],
            "wilayah": ["Pesawaran", "Pringsewu", "Metro"],
            "kanal": ["agen", "cabang", "daring"],
            "usia": [28, 44, 35],
            "tanggungan": [3, 4, 1],
            "lama_usaha_tahun": [6.0, np.nan, 2.0],
            "penghasilan_bulanan": [6_760_000.0, 4_000_000.0, 8_500_000.0],
            "ragam_penghasilan": [0.28, 0.43, 0.15],
            "plafon_diajukan": [14_560_000.0, 4_760_000.0, 20_000_000.0],
            "tenor_bulan": [12, 36, 24],
            "bunga_tahunan": [0.099, 0.1916, 0.12],
            "angsuran_bulanan": [1_333_000.0, 208_000.0, 950_000.0],
            "rata_saldo_90h": [1_231_000.0, np.nan, 5_000_000.0],
            "jumlah_tunggakan_12b": [1, 0, 0],
            "status_restrukturisasi": [np.nan, "ya", np.nan],
            TARGET_COL: [0, 1, 0],
        }
    )


def test_split_features_target_drops_id_and_date_cols():
    df = _sample_df()
    X, y = split_features_target(df)
    assert TARGET_COL not in X.columns
    assert "pengajuan_id" not in X.columns
    assert "tanggal_pengajuan" not in X.columns
    assert "periode" not in X.columns
    assert y is not None
    assert y.tolist() == [0, 1, 0]


def test_build_preprocessor_imputes_missing_without_nan():
    df = _sample_df()
    X, _ = split_features_target(df)
    preprocessor = build_preprocessor(scale_numeric=False)
    transformed = preprocessor.fit_transform(X)
    assert transformed.shape[0] == 3
    assert not np.isnan(transformed).any()
