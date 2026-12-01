<div align="center">

# 🏦 Prediksi Gagal Bayar Pinjaman Kredit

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
| 🗃️ **Data** | Dataset praktikum MLOps: _[nama dataset]_. Fitur: _[daftar fitur]_. Target: _[kolom target]_. |
| 📐 **Evaluasi** | PR-AUC, Precision, Recall, dan F1-Score. |
| 🔌 **Penyajian** | REST API dengan FastAPI di dalam Docker. |

## ⚙️ Teknologi

| Bagian | Tools |
| :--- | :--- |
| Data & Modeling | ![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white) ![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![XGBoost](https://img.shields.io/badge/XGBoost-2E7D32) ![Optuna](https://img.shields.io/badge/Optuna-2C5BB4) |
| Versioning | ![Git](https://img.shields.io/badge/Git-F05032?logo=git&logoColor=white) ![GitHub](https://img.shields.io/badge/GitHub-181717?logo=github&logoColor=white) ![DVC](https://img.shields.io/badge/DVC-945DD6?logo=dvc&logoColor=white) |
| Tracking & Registry | ![MLflow](https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white) |
| Serving | ![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white) ![Docker](https://img.shields.io/badge/Docker_Compose-2496ED?logo=docker&logoColor=white) |
| CI/CD & Testing | ![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-2088FF?logo=githubactions&logoColor=white) ![pytest](https://img.shields.io/badge/pytest-0A9EDC?logo=pytest&logoColor=white) ![Ruff](https://img.shields.io/badge/Ruff-261230?logo=ruff&logoColor=white) |
| Monitoring | ![Evidently](https://img.shields.io/badge/Evidently-ED0500) |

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
