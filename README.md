# Workflow-CI — Automated Retraining, Artifact Storage & Docker Hub Push

**Nama Siswa:** Faishal Anwar Hasyim  
**Username Dicoding:** `anwarfaishal86`  
**GitHub:** [Faishal-Anwar](https://github.com/Faishal-Anwar)

## Tentang Proyek
Repositori ini merupakan bagian **Kriteria 3 (Advance)** pada proyek akhir kelas **Membangun Sistem Machine Learning (MSML)** Dicoding. Workflow CI berbasis GitHub Actions menjalankan **MLflow Project** untuk melatih ulang model prediksi risiko diabetes secara otomatis, menyimpan artefak model ke repositori GitHub dan GitHub Actions Artifacts, serta membangun dan mempublikasikan Docker image ke Docker Hub menggunakan `mlflow models build-docker`.

## Struktur Folder
```text
Workflow-CI/
├── .github/
│   └── workflows/
│       └── ci.yml                       # GitHub Actions CI workflow
├── MLProject/
│   ├── MLProject                        # Definisi entry point MLflow Project
│   ├── conda.yaml                       # Spesifikasi environment Conda/Pip
│   ├── modelling.py                     # Script training & logging MLflow
│   └── diabetes_preprocessing/          # Dataset hasil preprocessing siap latih
├── mlruns_artifacts/                    # Artefak model hasil CI run terbaru
├── dockerhub_link.txt                   # Tautan image Docker Hub
└── README.md
```

## GitHub Secrets yang Digunakan
- `DOCKER_USERNAME`: Username akun Docker Hub
- `DOCKER_PASSWORD`: Personal Access Token (PAT) Docker Hub
