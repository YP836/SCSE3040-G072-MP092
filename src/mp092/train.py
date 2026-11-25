"""Model training, MLflow tracking, and Model Registry promotion for MP092."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]

MODEL_REGISTRY = {
    "ridge": (Ridge, True),
    "random_forest": (RandomForestRegressor, False),
    "gradient_boosting": (GradientBoostingRegressor, False),
}


def load_params(params_path: Path | None = None) -> dict[str, Any]:
    """Load pipeline configuration from params.yaml using yaml.safe_load."""
    path = params_path or (ROOT / "params.yaml")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest for a file in fixed-size chunks."""
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_pipeline(
    model_type: str,
    model_params: dict[str, Any],
    numeric_features: list[str],
    categorical_features: list[str],
) -> Pipeline:
    """Build a preprocessing + regression scikit-learn Pipeline."""
    if model_type not in MODEL_REGISTRY:
        raise ValueError(f"Unsupported model type: {model_type}")

    estimator_cls, scale_numeric = MODEL_REGISTRY[model_type]

    numeric_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    categorical_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline(numeric_steps), numeric_features),
            ("cat", Pipeline(categorical_steps), categorical_features),
        ]
    )

    estimator = estimator_cls(**model_params)
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])


def update_findings_tracking(
    findings_path: Path,
    experiment_name: str,
    best_run_id: str,
    registered_model_name: str,
    champion_version: str | int,
) -> None:
    """Populate the tracking section of reports/findings.yaml."""
    with findings_path.open("r", encoding="utf-8") as f:
        findings = yaml.safe_load(f) or {}

    findings["tracking"] = {
        "experiment_name": experiment_name,
        "best_run_id": best_run_id,
        "registered_model_name": registered_model_name,
        "champion_version": int(champion_version)
        if str(champion_version).isdigit()
        else str(champion_version),
    }

    with findings_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(findings, f, sort_keys=False)


def train_and_register(
    params: dict[str, Any],
    root_dir: Path = ROOT,
    update_findings: bool = True,
) -> dict[str, Any]:
    """Train candidate v1 models, track in MLflow, register best as champion."""
    data_cfg = params["data"]
    split_cfg = params["split"]
    mlflow_cfg = params["mlflow"]
    outputs_cfg = params["outputs"]

    raw_train_path = root_dir / data_cfg["raw_train"]
    cleaned_train_path = root_dir / data_cfg["cleaned_train"]
    model_output_path = root_dir / outputs_cfg["model_path"]
    findings_path = root_dir / outputs_cfg["findings_path"]

    data_sha256 = compute_sha256(raw_train_path)
    df = pd.read_csv(cleaned_train_path)

    numeric_features = list(data_cfg["numeric_features"])
    categorical_features = list(data_cfg["categorical_features"])
    feature_columns = numeric_features + categorical_features
    target_column = data_cfg["target"]

    X = df[feature_columns]
    y = df[target_column]

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=split_cfg["test_size"],
        random_state=split_cfg["random_state"],
    )

    tracking_uri = mlflow_cfg["tracking_uri"]
    if tracking_uri.startswith("sqlite:///") and not Path(tracking_uri.removeprefix("sqlite:///")).is_absolute():
        db_rel = tracking_uri.removeprefix("sqlite:///")
        tracking_uri = f"sqlite:///{(root_dir / db_rel).as_posix()}"

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(mlflow_cfg["experiment_name"])

    best_result: dict[str, Any] | None = None
    run_results: list[dict[str, Any]] = []

    for config_name, model_cfg in params["models"].items():
        model_type = model_cfg["type"]
        model_params = dict(model_cfg.get("params", {}))

        pipeline = build_pipeline(
            model_type=model_type,
            model_params=model_params,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
        )
        pipeline.fit(X_train, y_train)
        val_predictions = pipeline.predict(X_val)
        mae = float(mean_absolute_error(y_val, val_predictions))

        with mlflow.start_run(run_name=config_name) as run:
            log_params = {
                "model_config": config_name,
                "model_type": model_type,
                "stage": "v1",
                "test_size": split_cfg["test_size"],
                "random_state": split_cfg["random_state"],
                "data_sha256": data_sha256,
                **model_params,
            }
            mlflow.log_params(log_params)
            mlflow.log_metric("mae", mae)
            model_info = mlflow.sklearn.log_model(
                pipeline,
                name="model",
                serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            )

            entry = {
                "config_name": config_name,
                "model_type": model_type,
                "mae": mae,
                "run_id": run.info.run_id,
                "model_uri": model_info.model_uri,
                "pipeline": pipeline,
            }
            run_results.append(entry)

            if best_result is None or mae < best_result["mae"]:
                best_result = entry

    assert best_result is not None, "At least one model configuration is required."

    registered_model_name = mlflow_cfg["registered_model_name"]
    champion_alias = mlflow_cfg["champion_alias"]

    reg_version = mlflow.register_model(
        model_uri=best_result["model_uri"],
        name=registered_model_name,
    )

    client = MlflowClient(tracking_uri=tracking_uri)
    client.set_registered_model_alias(
        name=registered_model_name,
        alias=champion_alias,
        version=reg_version.version,
    )

    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_result["pipeline"], model_output_path)

    if update_findings and findings_path.exists():
        update_findings_tracking(
            findings_path=findings_path,
            experiment_name=mlflow_cfg["experiment_name"],
            best_run_id=best_result["run_id"],
            registered_model_name=registered_model_name,
            champion_version=reg_version.version,
        )

    return {
        "data_sha256": data_sha256,
        "runs": [
            {k: v for k, v in r.items() if k != "pipeline"} for r in run_results
        ],
        "best_config": best_result["config_name"],
        "best_mae": best_result["mae"],
        "best_run_id": best_result["run_id"],
        "registered_model_name": registered_model_name,
        "champion_version": reg_version.version,
        "model_path": str(model_output_path),
    }


def main() -> None:
    """Run v1 training pipeline from repository root."""
    params = load_params(ROOT / "params.yaml")
    summary = train_and_register(params=params, root_dir=ROOT, update_findings=True)

    print("\n========== MP092 V1 TRAINING SUMMARY ==========")
    print("data_sha256:", summary["data_sha256"])
    for run in summary["runs"]:
        print(
            f"Run {run['config_name']} ({run['model_type']}): "
            f"MAE={run['mae']:.4f}, run_id={run['run_id']}"
        )
    print(
        f"\nBest model: {summary['best_config']} "
        f"(MAE={summary['best_mae']:.4f}, run_id={summary['best_run_id']})"
    )
    print(
        f"Registered: {summary['registered_model_name']} "
        f"v{summary['champion_version']} [alias=champion]"
    )
    print("Saved model artifact to:", summary["model_path"])


if __name__ == "__main__":
    main()
