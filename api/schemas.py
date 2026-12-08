"""Pydantic schemas for Credit Default Risk Prediction API (K4 - Serving & Docker).

Author: Nadya Ratu Anjani (NIM: 123450083)
Kelompok 3 MLOps - Sains Data ITERA
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class CreditApplicationRequest(BaseModel):
    """Input schema for credit default risk prediction."""

    usia: int = Field(..., ge=17, le=100, description="Usia peminjam (tahun)")
    tanggungan: int = Field(..., ge=0, le=20, description="Jumlah tanggungan keluarga")
    lama_usaha_tahun: float | None = Field(
        default=None, ge=0.0, le=80.0, description="Lama usaha (tahun)"
    )
    penghasilan_bulanan: float = Field(
        ..., gt=0.0, description="Penghasilan bulanan peminjam (Rupiah)"
    )
    ragam_penghasilan: float = Field(
        ..., ge=0.0, description="Keragaman sumber penghasilan"
    )
    plafon_diajukan: float = Field(
        ..., gt=0.0, description="Plafon pinjaman yang diajukan (Rupiah)"
    )
    tenor_bulan: int = Field(..., gt=0, le=360, description="Tenor pinjaman (bulan)")
    bunga_tahunan: float = Field(
        ..., ge=0.0, le=100.0, description="Suku bunga tahunan (%)"
    )
    angsuran_bulanan: float = Field(
        ..., gt=0.0, description="Besar angsuran bulanan (Rupiah)"
    )
    rata_saldo_90h: float | None = Field(
        default=None, ge=0.0, description="Rata-rata saldo 90 hari terakhir (Rupiah)"
    )
    jumlah_tunggakan_12b: int = Field(
        ..., ge=0, description="Jumlah tunggakan dalam 12 bulan terakhir"
    )
    segmen: str = Field(..., min_length=1, description="Segmen peminjam")
    wilayah: str = Field(..., min_length=1, description="Wilayah domisili peminjam")
    kanal: str = Field(..., min_length=1, description="Kanal pengajuan kredit")
    status_restrukturisasi: str | None = Field(
        default="tidak", description="Status restrukturisasi ('tidak' atau 'ya')"
    )


class PredictionResponse(BaseModel):
    """Output schema for /predict endpoint."""

    probabilitas_gagal_bayar: float = Field(
        ..., ge=0.0, le=1.0, description="Probabilitas gagal bayar (0.0 - 1.0)"
    )
    prediksi_gagal_bayar: int = Field(
        ..., ge=0, le=1, description="Label prediksi (0 = tidak gagal bayar, 1 = gagal bayar)"
    )
    model_uri: str = Field(..., description="URI model MLflow yang digunakan")
    model_source: str = Field(..., description="Sumber model (mlflow_champion atau fallback)")
    timestamp: str = Field(..., description="Waktu prediksi dalam format ISO-8601 UTC")


class HealthResponse(BaseModel):
    """Output schema for /health endpoint."""

    status: str
    model_uri: str
    model_loaded: bool
    model_source: str
    author: str = "Nadya Ratu Anjani (123450083)"
