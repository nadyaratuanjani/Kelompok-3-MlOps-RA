
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
TARGET = "gagal_bayar"

def split_dataset():
    input_path = Path("data/raw/kredit_sumatera.csv")
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)

    if TARGET not in df.columns:
        raise ValueError(f"Kolom target {TARGET} tidak ditemukan.")

    if df[TARGET].isna().any():
        raise ValueError("Target memiliki nilai kosong.")

    # 70% data latih dan 30% data sementara
    train, temp = train_test_split(
        df,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=df[TARGET]
    )

    # 15% validation dan 15% test
    val, test = train_test_split(
        temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=temp[TARGET]
    )

    train.to_csv(output_dir / "train.csv", index=False)
    val.to_csv(output_dir / "val.csv", index=False)
    test.to_csv(output_dir / "test.csv", index=False)

    print("=" * 50)
    print("HASIL STRATIFIED DATA SPLIT")
    print("=" * 50)

    for name, data in [
        ("Train", train),
        ("Validation", val),
        ("Test", test)
    ]:
        print(f"\n{name}: {len(data)} baris")
        print(data[TARGET].value_counts().sort_index().to_dict())

    print("\nTotal data:", len(train) + len(val) + len(test))
    print("File tersimpan di:", output_dir)
    print("\nDATA SPLIT BERHASIL")


if __name__ == "__main__":
    split_dataset()
