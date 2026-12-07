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
│   └── monitoring/    # laporan drift
├── api/
│   ├── main.py        # FastAPI
│   └── schemas.py     # Pydantic
├── tests/
├── reports/
├── Dockerfile
├── docker-compose.yml
├── dvc.yaml
├── requirements.txt
├── MLOPS_Kel03_Proposal.pdf
├── MODEL_CARD.md
└── README.md
```

## 🎓 Anggota Kelompok 3

| No | Nama | NIM |
| :---: | :--- | :---: |
| 1 | Dea Amanda | 123450006 |
| 2 | Benget Sidabutar | 123450060 |
| 3 | Hanna Gresia Sinaga | 123450038 |
| 4 | Nadya Ratu Anjani | 123450083 |
| 5 | Marshanda Putri P | 121450020 |

---

<div align="center">

*Kelompok 3 · Proyek Akhir MLOps 2026*

</div>
