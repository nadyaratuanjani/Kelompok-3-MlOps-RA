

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


def validate_dataset(file_path):
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {path}")

    df = pd.read_csv(path)

    print("=" * 50)
    print("VALIDASI DATASET KREDIT SUMATERA")
    print("=" * 50)

    # 1. Validasi struktur kolom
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

    # 2. Validasi ID
    if df["pengajuan_id"].duplicated().any():
        raise ValueError("Ditemukan pengajuan_id yang duplikat.")

    # 3. Validasi target
    if df["gagal_bayar"].isna().any():
        raise ValueError("Kolom target gagal_bayar memiliki nilai kosong.")

    target_values = set(df["gagal_bayar"].unique())

    if not target_values.issubset({0, 1}):
        raise ValueError(f"Nilai target tidak valid: {target_values}")

    # 4. Validasi rentang nilai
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
                f"Kolom {col} memiliki {invalid_range.sum()} "
                "nilai di luar rentang yang ditentukan."
            )

        print(f"{col}: Rentang nilai valid")

    # 5. Pemeriksaan missing value
    print("\nPEMERIKSAAN MISSING VALUE")

    missing_counts = df.isna().sum()

    for col, count in missing_counts.items():
        print(f"{col}: {count}")

    total_missing = int(missing_counts.sum())
    print(f"\nTotal missing value: {total_missing}")

    # 6. Ringkasan hasil
    print("\nRINGKASAN VALIDASI")
    print(f"Jumlah baris       : {len(df)}")
    print(f"Jumlah kolom       : {len(df.columns)}")
    print("Struktur kolom     : Sesuai (19 kolom)")
    print("ID duplikat        : Tidak ditemukan")
    print("Target kosong      : Tidak ditemukan")
    print(f"Nilai target       : {sorted(target_values)}")
    print("Rentang nilai      : Valid")
    print("Missing value      : Sudah diperiksa")
    print("\nVALIDASI BERHASIL")


if __name__ == "__main__":
    validate_dataset("data/raw/kredit_sumatera.csv")
