<div align="center">

# 🏦 Klasifikasi Gagal Bayar Pinjaman Kredit

### Data Versioning & Experiment Tracking dengan XGBoost

[![CI](https://github.com/nadyaratuanjani/Kelompok-3-MlOps-RA/actions/workflows/ci.yml/badge.svg)](https://github.com/nadyaratuanjani/Kelompok-3-MlOps-RA/actions/workflows/ci.yml)

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Model-2E7D32?style=for-the-badge)
![DVC](https://img.shields.io/badge/DVC-Versioning-945DD6?style=for-the-badge&logo=dvc&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)

**Kelompok 3 · Machine Learning Operations · Sains Data ITERA 2026**

</div>

---

## 🧭 Tentang Proyek

Proyek ini membangun pipeline MLOps untuk memperkirakan risiko gagal bayar pada pinjaman kredit. Setiap versi data dilacak dengan **DVC** dan setiap eksperimen dicatat di **MLflow**, sehingga hasil model dapat ditelusuri dan diulang.

### ❓ Rumusan Masalah

Lembaga pemberi pinjaman menghadapi risiko gagal bayar ketika peminjam tidak memenuhi kewajiban angsuran, sementara proporsi gagal bayar pada data historis hanya **8,30%**. Proyek ini membangun sistem klasifikasi gagal bayar menggunakan **XGBoost** (dibandingkan dengan *baseline* Logistic Regression dan Random Forest) dalam pipeline MLOps *end-to-end* agar proses pelatihan, validasi, *deployment* API, pemantauan *drift*, dan *retraining* model berjalan *reproducible* dan terukur.

### 👤 Pengguna Model

Analis kredit pada lembaga pemberi pinjaman. Model digunakan sebagai pendukung keputusan sebelum persetujuan kredit melalui *endpoint* REST API (`/predict`) yang menerima data pengajuan nasabah dan mengembalikan probabilitas gagal bayar beserta label prediksi (**0** = tidak gagal bayar, **1** = gagal bayar).

## 🗺️ Alur Pipeline

```mermaid
flowchart LR
    subgraph DATA["Data"]
        A[("Dataset")] --> B["DVC"] --> C["Validasi dan Split"]
    end
    subgraph MODEL["Model"]
        D["Preprocessing"] --> E["XGBoost + Optuna"] --> F["MLflow Tracking"] --> G["Model Registry"]
    end
    subgraph PROD["Produksi"]
        H["FastAPI + Docker"] --> I["Monitoring Evidently"]
    end
    C --> D
    G --> H
    I -. "drift: retraining" .-> A
```

## 🧩 ML Canvas

| Komponen | Penjelasan |
| :--- | :--- |
| ⚠️ **Latar Belakang** | Gagal bayar menimbulkan kerugian bagi pemberi pinjaman, sehingga risiko pemohon perlu dinilai secara konsisten. |
| 🤝 **Manfaat** | Membantu analis kredit dengan skor risiko. Keputusan akhir tetap di tangan manusia. |
| 🏁 **Tujuan** | Membangun pipeline klasifikasi yang reproducible, teruji, dan dapat dipantau. |
| 🌲 **Pendekatan** | **XGBoost** sebagai model utama, dibandingkan dengan Logistic Regression dan Random Forest. |
| 🗃️ **Data** | Dataset Kredit Sumatera (32.400 pengajuan, 2022–2024) yang mencakup fitur: `Segmen`, `Wilayah`, `Kanal`, `Usia`, `Tanggungan`, `Lama Usaha (tahun)`, `Penghasilan Bulanan`, `Ragam Penghasilan`, `Plafon Diajukan`, `Tenor (bulan)`, `Bunga Tahunan`, `Angsuran Bulanan`, `Rata-rata Saldo 90 Hari`, `Jumlah Tunggakan 12 Bulan`. Target: `gagal_bayar`. |
| 📐 **Evaluasi** | ROC-AUC, Precision, Recall, dan F1-Score. |
| 🔌 **Penyajian** | REST API dengan FastAPI di dalam Docker. |

## 🗂️ Struktur Repositori

```text
.
├── .github/workflows/ci.yml
├── data/
│   ├── raw.dvc
│   └── README.md
├── src/
│   ├── data/          # load, validasi, split
│   ├── features/      # preprocessing
│   ├── models/        # train, evaluate, register
│   └── monitoring/    # monitor drift (K6), retraining & promosi (K7)
├── api/
│   ├── main.py        # FastAPI
│   └── schemas.py     # Pydantic
├── tests/
├── reports/           # laporan Evidently HTML & perbandingan v1 vs v2
├── Dockerfile
├── docker-compose.yml
├── dvc.yaml
├── requirements.txt
├── MLOPS_Kel03_Proposal.pdf
├── MODEL_CARD.md
└── README.md
```

## 📈 Monitoring Drift & Retraining Otomatis (K6–K7)

### ▶️ Cara Menjalankan

1. **Monitoring Data Drift & Kinerja Model (K6):**
   ```bash
   python -m src.monitoring.monitor
   ```
   Menghasilkan laporan visual HTML di `reports/drift_performance_report.html` serta ringkasan metrik dan status pemicu di `reports/monitoring_summary.json`.

2. **Retraining & Promosi Model (K7):**
   ```bash
   python -m src.monitoring.retrain
   ```
   Melatih kandidat model `v2` pada data hingga `2024-10`, mengevaluasinya secara adil melawan `v1` pada periode `2024-11` s.d. `2024-12`, dan otomatis mempromosikan `v2` menjadi `@champion` jika lolos gerbang promosi.

### 📊 Hasil Deteksi Drift & Perbandingan Model (`v1` vs `v2`)

* **Pemicu Retraining (K6):** Terdeteksi pergeseran distribusi signifikan pada fitur **`kanal`** ($\text{PSI} = 0.2218 \ge 0.20$) serta penurunan kinerja model `v1` ($\text{F1-Score}$ turun $0.1465$ dari $0.9022 \rightarrow 0.7556$ dan $\text{Recall}$ turun $0.2262$ dari $0.8985 \rightarrow 0.6724$).
* **Evaluasi & Keputusan Promosi (K7):**

| Versi Model | Registry Version & Alias | Periode Data Latih | Recall (Kelas 1) | F1-Score | ROC-AUC | Status | Run ID MLflow |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| **v1 (Baseline Prod)** | v3 (`@previous`) | `2022-01` s.d. `2024-05` | 0.6569 | 0.7424 | 0.8930 | Digantikan | `3a41930c24e84fe0810ef4d6e78ab95b` |
| **v2 (Retrained)** | v5 (`@champion`) | `2022-01` s.d. `2024-10` | 0.7108 | 0.7652 | 0.9115 | **PROMOTED_TO_CHAMPION** | `05e5742ebcaa45498c84662f32b960c9` |

## 🤖 Deklarasi Penggunaan AI (*AI Usage Disclosure*)

Dalam pengerjaan proyek ini, perangkat kecerdasan buatan digunakan sebagai asisten pengembangan, *debugging*, dan penyusunan dokumentasi dengan pengawasan serta validasi penuh oleh anggota tim:

| Perangkat AI | Bagian / Ruang Lingkup | Aktivitas yang Dibantu | Verifikasi & Validasi Tim |
| :--- | :--- | :--- | :--- |
| **Google Gemini** | Monitoring Drift (`K6`) & Retraining (`K7`) | • Menyusun kerangka skrip `src/monitoring/monitor.py` (perhitungan PSI, KS-test, dan integrasi `evidently`).<br>• Menyusun logika pipeline retraining `src/monitoring/retrain.py`, kalibrasi `scale_pos_weight`, dan otomatisasi promosi alias `@champion` di MLflow.<br>• Membuat unit test `tests/test_monitoring.py` dan mengatasi konflik kompatibilitas versi `pandas<3.0` dengan `evidently`.<br>• Menyusun dokumentasi perbandingan metrik `v1` vs `v2` dan deskripsi Pull Request. | Seluruh kode dijalankan secara lokal di `.venv`, diuji menggunakan `pytest` (9 *passed*), serta diverifikasi bahwa model `v2` (versi 5) memenuhi seluruh ambang promosi (`Recall` 0,7108; `F1` 0,7652; `ROC-AUC` 0,9115) tanpa *data leakage*. |
| *(Isi jika ada, misal: GitHub Copilot / ChatGPT / Claude)* | *(Misal: Data / Pemodelan / API / CI)* | *(Sesuaikan dengan kontribusi anggota tim lainnya)* | *(Diperiksa melalui code review Pull Request & GitHub Actions CI)* |

## 🎓 Anggota Kelompok 3

| No | Nama | NIM |
| :---: | :--- | :---: |
| 1 | Dea Amanda | 123450006 |
| 2 | Benget Sidabutar | 123450047 |
| 3 | Hanna Gresia Sinaga | 123450038 |
| 4 | Nadya Ratu Anjani | 123450083 |
| 5 | Marshanda Putri P | 121450020 |

---

<div align="center">

*Kelompok 3 · Proyek Akhir MLOps 2026*

</div>