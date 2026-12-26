# End-to-End MLOps CI/CD Pipeline — Diabetes Risk Prediction

[![MLflow Project CI](https://github.com/Faishal-Anwar/Workflow-CI/actions/workflows/ci.yml/badge.svg)](https://github.com/Faishal-Anwar/Workflow-CI/actions/workflows/ci.yml)
[![Docker Hub](https://img.shields.io/badge/Docker%20Hub-faishalanwar%2Fdiabetes--risk--model-2496ED?logo=docker&logoColor=white)](https://hub.docker.com/r/faishalanwar/diabetes-risk-model)
![MLflow](https://img.shields.io/badge/MLflow-2.19.0-0194E2?logo=mlflow&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-blue)

Production **MLOps Continuous Integration & Delivery (CI/CD)** repository that automatically retrains a Diabetes Risk Screening model via **MLflow Project**, versions model artifacts in GitHub & Actions, packages a reproducible serving container using `mlflow models build-docker`, and publishes it to **Docker Hub** — integrated with live **Prometheus + Grafana** drift monitoring & alerting.

---

## End-to-End MLOps System Architecture

```mermaid
flowchart LR
    A["Git Push / Trigger\n(GitHub Actions CI)"] --> B["MLflow Project\n(mlflow run MLProject)"]
    B --> C["Artifact Versioning\nGitHub Repo + Actions Artifacts"]
    B --> D["mlflow models build-docker\n(python:3.12-slim)"]
    D --> E["Docker Hub Registry\nfaishalanwar/diabetes-risk-model:latest"]
    E --> F["Model Serving Container\nPOST :5002/invocations"]
    F --> G["Prometheus Exporter Proxy\n12 API, Drift & System Metrics"]
    G --> H["Prometheus Scraper\n(:9090)"]
    H --> I["Grafana Dashboard\n+ 3 Automated Firing Alerts"]
```

---

## Model Performance Summary (Unseen Test Set, 19,226 Patients)

| Model | Test Accuracy | Test Precision | Test Recall | Test F1-Score | Test ROC-AUC | Test Log-Loss |
|---|---:|---:|---:|---:|---:|---:|
| Baseline Random Forest | `0.9718` | `1.0000` | `0.6798` | `0.8094` | `0.9682` | `0.0949` |
| **Tuned Gradient Boosting (CI Production Model)** | **`0.9714`** | **`0.9767`** | **`0.6922`** | **`0.8102`** | **`0.9775`** | **`0.0835`** |

---

## Production Serving, Monitoring & Drift Alerting Showcase

### 1. Live Model Serving from Docker Hub Container (`5002 -> 8080`)
![Docker Model Serving](assets/01_docker_model_serving.png)

### 2. Grafana 12-Metric Production Dashboard (API, Drift & System Resources)
![Grafana Dashboard](assets/02_grafana_monitoring_dashboard.png)

### 3. Automated Prediction & Data Drift Alerting (Live Firing Rule & Notification)
| Live Firing Alert Rule (`model_diabetes_positive_rate > 20%`) | Automated Firing Alert Notification |
|---|---|
| ![Alert Rule](assets/03_grafana_drift_alert_rule.png) | ![Alert Notification](assets/04_grafana_firing_notification.png) |

### 4. Test Set Evaluation Confusion Matrix
![Test Confusion Matrix](assets/05_test_confusion_matrix.png)

---

## Quickstart: Pull & Serve Production Model in 2 Commands

```bash
# 1. Pull latest verified Docker image from Docker Hub
docker pull faishalanwar/diabetes-risk-model:latest

# 2. Run serving container (port 5002 -> container 8080)
docker run -d --name diabetes-risk-serving -p 5002:8080 faishalanwar/diabetes-risk-model:latest

# 3. Verify health & send a test inference request
curl http://127.0.0.1:5002/ping
curl -X POST http://127.0.0.1:5002/invocations \
  -H "Content-Type: application/json" \
  -d '{"dataframe_split":{"columns":["gender_encoded","age","hypertension","heart_disease","bmi","HbA1c_level","blood_glucose_level","bmi_category","age_group","smoking_current","smoking_former","smoking_never","smoking_no_info"],"data":[[0,1.5,1,0,1.2,1.8,2.1,3,3,0,1,0,0]]}}'
```

---

## Repository Structure

```text
Workflow-CI/
├── .github/
│   └── workflows/
│       └── ci.yml                       # 15-step CI: train, store artifacts, build & push Docker
├── MLProject/
│   ├── MLProject                        # MLflow Project entry point & parameters
│   ├── conda.yaml                       # Reproducible environment spec
│   ├── modelling.py                     # Parameterized training & MLflow logging script
│   ├── diabetes_preprocessing/          # Preprocessed train & test datasets
│   └── Tautan_ke_Docker_Hub.txt         # Docker Hub image reference
├── mlruns_artifacts/                    # Latest CI-trained MLflow model & evaluation artifacts
├── assets/                              # Production serving, Grafana & alert visuals
├── dockerhub_link.txt
├── LICENSE
└── README.md
```

---

## Related Portfolio Repositories
- **Stage 1 — Data Experimentation & Automated Preprocessing CI:** [Eksperimen_SML_Faishal-Anwar](https://github.com/Faishal-Anwar/Eksperimen_SML_Faishal-Anwar)
- **Deep Learning Multi-Horizon Forecasting:** [bitcoin-multistep-seq2seq-lstm](https://github.com/Faishal-Anwar/bitcoin-multistep-seq2seq-lstm)

## Author
**Faishal Anwar Hasyim** — [GitHub @Faishal-Anwar](https://github.com/Faishal-Anwar)
