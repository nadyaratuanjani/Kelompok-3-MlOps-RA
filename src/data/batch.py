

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

VALUE_RANGES = {
    "usia": (18, 100),
    "tanggungan": (0, None),
    "lama_usaha_tahun": (0, None),
    "penghasilan_bulanan": (0, None),
    "plafon_diajukan": (0, None),
    "tenor_bulan": (1, None),
    "bunga_tahunan": (0, None),
    "angsuran_bulanan": (0, None),
    "rata_saldo_90h": (0, None),
    "jumlah_tunggakan_12b": (-1, None),
}


def validate_batch(file_path):
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"File batch tidak ditemukan: {path}"
        )

    df = pd.read_csv(path)

    print("=" * 45)
    print("VALIDASI BATCH DATA BARU")
    print("=" * 45)

    # 1. Validasi struktur kolom
    missing_columns = [
        col for col in EXPECTED_COLUMNS if col not in df.columns
    ]
    extra_columns = [
        col for col in df.columns
        if col not in EXPECTED_COLUMNS
    ]

    if missing_columns or extra_columns:
        raise ValueError(
            f"Skema batch tidak sesuai.\n"
            f"Kolom hilang: {missing_columns}\n"
            f"Kolom tambahan: {extra_columns}"
        )

    if df.columns.tolist() != EXPECTED_COLUMNS:
        raise ValueError("Urutan kolom batch tidak sesuai.")

    # 2. Validasi ID
    if df["pengajuan_id"].duplicated().any():
        raise ValueError("Ditemukan pengajuan_id duplikat.")

    # 3. Validasi rentang nilai
    print("\nVALIDASI RENTANG NILAI")

    for col, (min_value, max_value) in VALUE_RANGES.items():
        numeric_values = pd.to_numeric(df[col], errors="coerce")

        invalid_format = df[col].notna() & numeric_values.isna()

        if invalid_format.any():
            raise ValueError(
                f"Kolom {col} memiliki nilai bukan numerik."
            )

        invalid_range = pd.Series(False, index=df.index)

        if min_value is not None:
            invalid_range |= numeric_values.notna() & (
                numeric_values < min_value
            )

        if max_value is not None:
            invalid_range |= numeric_values.notna() & (
                numeric_values > max_value
            )

        if invalid_range.any():
            raise ValueError(
                f"Kolom {col} memiliki nilai di luar rentang."
            )

        print(f"{col}: Rentang nilai valid")

    # 4. Pemeriksaan missing value
    print("\nPEMERIKSAAN MISSING VALUE")

    missing_counts = df.isna().sum()

    for col, count in missing_counts.items():
        print(f"{col}: {count}")

    print("\nTotal missing value:", int(missing_counts.sum()))

    # 5. Ringkasan
    print("\nJumlah baris:", len(df))
    print("Jumlah kolom:", len(df.columns))
    print("Skema kolom: Sesuai")
    print("ID duplikat: Tidak ditemukan")
    print("Rentang nilai: Valid")
    print("Missing value: Sudah diperiksa")
    print("\nBATCH BERHASIL DIVALIDASI")


if __name__ == "__main__":
    validate_batch("data/batch/batch_baru.csv")
