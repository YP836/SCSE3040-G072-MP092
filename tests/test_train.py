"""Tests for model training, MLflow tracking, and holdout predictions."""

from __future__ import annotations

from pathlib import Path

import joblib
import mlflow
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient

from src.mp092.predict import predict_holdout
from src.mp092.train import compute_sha256, train_and_register


def _make_synthetic_dataset(n_rows: int = 40) -> pd.DataFrame:
    teams = ["Team Alpha", "Team Beta", "Team Gamma"]
    languages = ["english", "hindi", "regional"]
    rows = []
    for i in range(n_rows):
        queue_wait = 60 + i * 10
        exp = 10.0 + (i % 6) * 5.0
        prev_calls = i % 10
        issues = None if i % 8 == 0 else float(1 + (i % 5))
        hour = 9 + (i % 12)
        age = 22 + (i % 50)
        lang = languages[i % len(languages)]
        team = teams[i % len(teams)]
        handle_min = 5.0 + 0.015 * queue_wait + 0.4 * (issues or 2.0) + 0.1 * prev_calls
        rows.append(
            {
                "record_id": f"R{i:05d}",
                "date": "2026-01-01",
                "queue_wait_sec": queue_wait,
                "agent_exp_months": exp,
                "previous_calls": prev_calls,
                "issue_count": issues,
                "hour": hour,
                "caller_age": age,
                "language": lang,
                "team": team,
                "handle_min": handle_min,
            }
        )
    return pd.DataFrame(rows)


def test_params_yaml_has_at_least_three_models():
    root = Path(__file__).resolve().parents[1]
    with (root / "params.yaml").open("r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    assert len(params["models"]) >= 3
    assert params["mlflow"]["tracking_uri"] == "sqlite:///mlflow.db"
    assert params["outputs"]["model_path"] == "models/model.joblib"


def test_train_register_and_predict_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    raw_dir = tmp_path / "data" / "raw"
    proc_dir = tmp_path / "data" / "processed"
    reports_dir = tmp_path / "reports"
    raw_dir.mkdir(parents=True)
    proc_dir.mkdir(parents=True)
    reports_dir.mkdir(parents=True)

    train_df = _make_synthetic_dataset(40)
    raw_train_path = raw_dir / "train.csv"
    train_df.to_csv(raw_train_path, index=False)

    cleaned_train_path = proc_dir / "train_clean.csv"
    train_df.to_csv(cleaned_train_path, index=False)

    holdout_df = train_df.drop(columns=["handle_min"]).iloc[:10].copy()
    holdout_path = proc_dir / "holdout_features_clean.csv"
    holdout_df.to_csv(holdout_path, index=False)

    findings_path = reports_dir / "findings.yaml"
    findings_path.write_text("group_id: G072\ntracking: {}\n", encoding="utf-8")

    params = {
        "data": {
            "raw_train": "data/raw/train.csv",
            "cleaned_train": "data/processed/train_clean.csv",
            "cleaned_holdout": "data/processed/holdout_features_clean.csv",
            "target": "handle_min",
            "numeric_features": [
                "queue_wait_sec",
                "agent_exp_months",
                "previous_calls",
                "issue_count",
                "hour",
                "caller_age",
            ],
            "categorical_features": ["language", "team"],
        },
        "split": {"test_size": 0.2, "random_state": 42},
        "mlflow": {
            "tracking_uri": f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
            "experiment_name": "test-mp092",
            "registered_model_name": "test-mp092-model",
            "champion_alias": "champion",
        },
        "models": {
            "ridge_1": {"type": "ridge", "params": {"alpha": 1.0}},
            "ridge_10": {"type": "ridge", "params": {"alpha": 10.0}},
            "rf": {
                "type": "random_forest",
                "params": {"n_estimators": 10, "max_depth": 4, "random_state": 42},
            },
        },
        "outputs": {
            "model_path": "models/model.joblib",
            "predictions_path": "predictions/holdout_predictions.csv",
            "findings_path": "reports/findings.yaml",
        },
    }

    summary = train_and_register(params=params, root_dir=tmp_path, update_findings=True)

    assert len(summary["runs"]) == 3
    assert summary["data_sha256"] == compute_sha256(raw_train_path)
    assert (tmp_path / "models" / "model.joblib").exists()

    client = MlflowClient(tracking_uri=params["mlflow"]["tracking_uri"])
    champ = client.get_model_version_by_alias("test-mp092-model", "champion")
    assert champ.run_id == summary["best_run_id"]

    run_data = client.get_run(summary["best_run_id"]).data
    assert run_data.params["data_sha256"] == compute_sha256(raw_train_path)
    assert "mae" in run_data.metrics

    loaded_model = joblib.load(tmp_path / "models" / "model.joblib")
    pred_sample = loaded_model.predict(
        holdout_df[
            params["data"]["numeric_features"] + params["data"]["categorical_features"]
        ]
    )
    assert len(pred_sample) == 10

    out_csv = predict_holdout(params=params, root_dir=tmp_path)
    pred_df = pd.read_csv(out_csv)
    assert list(pred_df.columns) == ["record_id", "prediction"]
    assert len(pred_df) == 10
    assert pred_df["prediction"].isna().sum() == 0

    mlflow.set_tracking_uri("")
