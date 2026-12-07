
from pathlib import Path
import pandas as pd

EXPECTED_COLUMNS = [
    "pengajuan_id",
    "tanggal_pengajuan",
    "periode",
    "segmen",
    "wilayah",
    "kanal",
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
    "status_restrukturisasi",
]

def validate_batch(file_path):
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File batch tidak ditemukan: {path}")

    df = pd.read_csv(path)

    missing_columns = [
        col for col in EXPECTED_COLUMNS if col not in df.columns
    ]
    extra_columns = [
        col for col in df.columns
        if col not in EXPECTED_COLUMNS and col != "gagal_bayar"
    ]

    if missing_columns or extra_columns:
        raise ValueError(
            f"Skema batch tidak sesuai.\n"
            f"Kolom hilang: {missing_columns}\n"
            f"Kolom tambahan: {extra_columns}"
        )

    if "gagal_bayar" in df.columns:
        raise ValueError(
            "Batch baru tidak boleh berisi target gagal_bayar."
        )

    if df["pengajuan_id"].duplicated().any():
        raise ValueError("Ditemukan pengajuan_id duplikat.")

    print("=" * 45)
    print("VALIDASI BATCH DATA BARU")
    print("=" * 45)
    print("Jumlah baris:", len(df))
    print("Jumlah kolom:", len(df.columns))
    print("Skema kolom: Sesuai")
    print("ID duplikat: Tidak ditemukan")
    print("Total missing value:", df.isna().sum().sum())
    print("\nBATCH BERHASIL DIVALIDASI")


if __name__ == "__main__":
    validate_batch("data/batch/batch_baru.csv")
