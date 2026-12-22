"""
Kriteria 3 (Workflow-CI): MLflow Project Model Training Script
Author: Faishal Anwar Hasyim (Dicoding: anwarfaishal86)

Dijalankan secara otomatis melalui `mlflow run MLProject` pada GitHub Actions CI.
Melatih RandomForestClassifier pada dataset diabetes ter-preprocess, mencatat parameter,
metrik, artefak evaluasi, dan model MLflow lengkap dengan signature & input example.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import seaborn as sns
from mlflow.models.signature import infer_signature
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.utils import estimator_html_repr


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Diabetes Risk Model via MLflow Project")
    parser.add_argument("--data-dir", type=str, default="diabetes_preprocessing")
    parser.add_argument("--n-estimators", type=int, default=180)
    parser.add_argument("--learning-rate", type=float, default=0.08)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--subsample", type=float, default=0.8)
    return parser.parse_args()


def plot_cm(y_true: np.ndarray, y_pred: np.ndarray, title: str, path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Tidak Diabetes (0)", "Diabetes (1)"],
        yticklabels=["Tidak Diabetes (0)", "Diabetes (1)"],
    )
    plt.title(title, fontweight="bold")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main() -> None:
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = base_dir / data_dir

    train_df = pd.read_csv(data_dir / "train_diabetes_preprocessed.csv")
    test_df = pd.read_csv(data_dir / "test_diabetes_preprocessed.csv")

    target_col = "diabetes"
    X_train = train_df.drop(columns=[target_col]).astype(float)
    y_train = train_df[target_col].values
    X_test = test_df.drop(columns=[target_col]).astype(float)
    y_test = test_df[target_col].values

    # Jika dijalankan melalui `mlflow run`, active_run sudah ada; jika standalone, buat run baru.
    active_run = mlflow.active_run()
    run_context = mlflow.start_run(run_id=active_run.info.run_id) if active_run else mlflow.start_run(run_name="CI_GB_Diabetes")

    with run_context as run:
        model = GradientBoostingClassifier(
            n_estimators=args.n_estimators,
            learning_rate=args.learning_rate,
            max_depth=args.max_depth,
            subsample=args.subsample,
            random_state=42,
        )
        model.fit(X_train, y_train)

        y_train_pred = model.predict(X_train)
        y_train_proba = model.predict_proba(X_train)[:, 1]
        y_test_pred = model.predict(X_test)
        y_test_proba = model.predict_proba(X_test)[:, 1]

        mlflow.log_params(
            {
                "model_type": "GradientBoostingClassifier",
                "n_estimators": args.n_estimators,
                "learning_rate": args.learning_rate,
                "max_depth": args.max_depth,
                "subsample": args.subsample,
                "random_state": 42,
            }
        )

        metrics = {
            "training_accuracy_score": float(accuracy_score(y_train, y_train_pred)),
            "training_precision_score": float(precision_score(y_train, y_train_pred, zero_division=0)),
            "training_recall_score": float(recall_score(y_train, y_train_pred, zero_division=0)),
            "training_f1_score": float(f1_score(y_train, y_train_pred, zero_division=0)),
            "training_roc_auc": float(roc_auc_score(y_train, y_train_proba)),
            "training_log_loss": float(log_loss(y_train, y_train_proba)),
            "test_accuracy_score": float(accuracy_score(y_test, y_test_pred)),
            "test_precision_score": float(precision_score(y_test, y_test_pred, zero_division=0)),
            "test_recall_score": float(recall_score(y_test, y_test_pred, zero_division=0)),
            "test_f1_score": float(f1_score(y_test, y_test_pred, zero_division=0)),
            "test_roc_auc": float(roc_auc_score(y_test, y_test_proba)),
            "test_pr_auc": float(average_precision_score(y_test, y_test_proba)),
            "test_log_loss": float(log_loss(y_test, y_test_proba)),
        }
        mlflow.log_metrics(metrics)

        signature = infer_signature(X_train, model.predict(X_train))
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            signature=signature,
            input_example=X_train.head(5),
            extra_pip_requirements=["sqlalchemy==2.0.36"],
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            (tmp / "estimator.html").write_text(estimator_html_repr(model), encoding="utf-8")
            (tmp / "metric_info.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            (tmp / "classification_report.json").write_text(
                json.dumps(classification_report(y_test, y_test_pred, output_dict=True), indent=2),
                encoding="utf-8",
            )
            plot_cm(y_train, y_train_pred, "Training Confusion Matrix (CI)", tmp / "training_confusion_matrix.png")
            plot_cm(y_test, y_test_pred, "Test Confusion Matrix (CI)", tmp / "test_confusion_matrix.png")

            for artifact_file in tmp.iterdir():
                mlflow.log_artifact(str(artifact_file))

        # Simpan run_id agar mudah diambil tahap CI selanjutnya (build-docker & upload artefak)
        run_id_out = Path(os.environ.get("RUN_ID_OUTPUT_PATH", str(base_dir.parent / "latest_run_id.txt")))
        run_id_out.write_text(run.info.run_id, encoding="utf-8")

        print("=== CI MLflow Project Training Complete ===")
        print(f"MLflow Run ID : {run.info.run_id}")
        print(f"Test Accuracy : {metrics['test_accuracy_score']:.4f}")
        print(f"Test F1-Score : {metrics['test_f1_score']:.4f}")
        print(f"Test ROC-AUC  : {metrics['test_roc_auc']:.4f}")


if __name__ == "__main__":
    main()
