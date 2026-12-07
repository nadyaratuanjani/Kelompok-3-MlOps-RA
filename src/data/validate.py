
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
    "gagal_bayar",
    "status_restrukturisasi",
]


def validate_dataset(file_path):
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {path}")

    df = pd.read_csv(path)

    print("=" * 50)
    print("VALIDASI DATASET KREDIT SUMATERA")
    print("=" * 50)

    missing_columns = [
        col for col in EXPECTED_COLUMNS if col not in df.columns
    ]
    extra_columns = [
        col for col in df.columns if col not in EXPECTED_COLUMNS
    ]

    if missing_columns or extra_columns:
        raise ValueError(
            f"Skema kolom tidak sesuai.\n"
            f"Kolom hilang: {missing_columns}\n"
            f"Kolom tambahan: {extra_columns}"
        )

    if df.columns.tolist() != EXPECTED_COLUMNS:
        raise ValueError("Urutan kolom tidak sesuai skema.")

    if df["pengajuan_id"].duplicated().any():
        raise ValueError("Ditemukan pengajuan_id yang duplikat.")

    if df["gagal_bayar"].isna().any():
        raise ValueError("Kolom target gagal_bayar memiliki nilai kosong.")

    target_values = set(df["gagal_bayar"].dropna().unique())
    if not target_values.issubset({0, 1}):
        raise ValueError(
            f"Nilai target tidak valid: {target_values}"
        )

    print(f"Jumlah baris       : {len(df)}")
    print(f"Jumlah kolom       : {len(df.columns)}")
    print("Struktur kolom     : Sesuai (19 kolom)")
    print("ID duplikat        : Tidak ditemukan")
    print("Target kosong      : Tidak ditemukan")
    print(f"Nilai target       : {sorted(target_values)}")
    print(f"Total missing value: {df.isna().sum().sum()}")
    print("\nVALIDASI BERHASIL")


if __name__ == "__main__":
    validate_dataset("data/raw/kredit_sumatera.csv")
