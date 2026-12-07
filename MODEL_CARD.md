# Model Card — Kredit Sumatera Default Prediction

## 1. Tujuan & Batas Penggunaan Model
- **Tujuan:** Memprediksi risiko gagal bayar pinjaman kredit (`gagal_bayar`: `0` = tidak gagal bayar, `1` = gagal bayar) sebagai sistem pendukung keputusan bagi analis kredit sebelum persetujuan pinjaman.
- **Batas Penggunaan:** Model **tidak** ditujukan untuk mengambil keputusan penolakan/persetujuan kredit secara otomatis tanpa tinjauan manusia. Keputusan akhir tetap berada di tangan analis kredit dengan mempertimbangkan kebijakan lembaga pembiayaan dan verifikasi dokumen nasabah.
- **Pengguna Target:** Analis kredit internal lembaga pemberi pinjaman (melalui endpoint FastAPI `/predict`).

## 2. Data Latih & Preprocessing
- **Sumber Data:** `kredit_sumatera.csv` (dataset simulasi internal praktikum MLOps Sains Data ITERA, 32.400 baris, 19 kolom, periode Januari 2022–Desember 2024).
- **Pembagian Data:**
  - Data historis (`2022-01` s.d. `2024-05`, 26.100 baris) dibagi menggunakan *stratified split* (`random_state=42`) menjadi `train` (70%), `val` (15%), dan `test` (15%).
  - Data batch baru (`2024-06` s.d. `2024-12`, 6.300 baris) ditahan untuk simulasi pemantauan drift dan *retraining* (K6–K7).
- **Ketidakseimbangan Kelas:** Proporsi `gagal_bayar = 1` sebesar **8,30%**, ditangani menggunakan *cost-sensitive weighting* (`scale_pos_weight` / `class_weight="balanced"`).
- **Penanganan *Missing Value* (Bebas *Data Leakage*):**
  - `lama_usaha_tahun` dan `rata_saldo_90h`: imputasi **median** (di-*fit* hanya pada data `train`).
  - `status_restrukturisasi`: diisi `'tidak'` (di-*encode* sebagai `0`, sedangkan `'ya'` sebagai `1`).

## 3. Hasil Evaluasi & Perbandingan Model
Eksperimen dilacak di MLflow (`kredit-sumatera-default`, 13 run termasuk tuning Optuna *nested runs*):

| Model / Run | Val Recall | Val Precision | Val F1-Score | Val ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| `lightgbm_baseline` (**@champion**) | **0.6689** | 0.8197 | **0.7366** | 0.8873 |
| `xgboost_optuna_best` | 0.6555 | **0.8305** | 0.7327 | 0.8894 |
| `random_forest_balanced` | 0.6823 | 0.7757 | 0.7260 | **0.9088** |
| `xgboost_baseline` | 0.7057 | 0.6656 | 0.6851 | 0.8977 |
| `baseline_logistic_regression` | 0.7291 | 0.5829 | 0.6478 | 0.9033 |

- **Performa Test Set Model `@champion` (`lightgbm_baseline`):**
  - **Recall (Kelas 1):** `0.6577` *(ambang minimum >= 0.65)*
  - **Precision (Kelas 1):** `0.7935`
  - **F1-Score:** `0.7193` *(ambang minimum >= 0.50)*
  - **ROC-AUC:** `0.8860` *(ambang minimum >= 0.75)*

## 4. Keterbatasan Model
- Dilatih pada data simulasi (`kredit_sumatera.csv`) sehingga distribusi fitur dan tingkat gagal bayar mungkin berbeda dengan data produksi lembaga keuangan nyata.
- Perubahan kondisi ekonomi makro atau kebijakan bunga dapat menurunkan performa seiring waktu (*concept/data drift*), sehingga memerlukan pemantauan berkala (PSI & F1/Recall) dan *retraining* v2.

## 5. Risiko Bias & Mitigasi
- **Risiko Bias Atribut Demografis & Wilayah:** Dataset memuat fitur `usia`, `tanggungan`, `wilayah`, dan `segmen` pekerjaan. Jika fitur tersebut berkorelasi dengan histori ketimpangan akses kredit pada data latih, model berisiko memberi skor risiko lebih tinggi secara tidak adil pada kelompok tertentu.
- **Mitigasi:** Melakukan audit performa per sub-kelompok (`wilayah`/`segmen`) saat evaluasi, mewajibkan peninjauan manual oleh analis kredit sebelum keputusan penolakan, dan memantau pergeseran distribusi fitur secara berkala melalui Evidently.
