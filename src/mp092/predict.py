"""Holdout batch prediction script for MP092."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.mp092.train import load_params


def predict_holdout(params: dict[str, Any], root_dir: Path = ROOT) -> Path:
    """Generate holdout predictions with exact columns record_id,prediction."""
    data_cfg = params["data"]
    outputs_cfg = params["outputs"]

    model_path = root_dir / outputs_cfg["model_path"]
    holdout_path = root_dir / data_cfg["cleaned_holdout"]
    predictions_path = root_dir / outputs_cfg["predictions_path"]

    feature_columns = list(data_cfg["numeric_features"]) + list(
        data_cfg["categorical_features"]
    )

    model = joblib.load(model_path)
    holdout_df = pd.read_csv(holdout_path)

    preds = model.predict(holdout_df[feature_columns])
    output_df = pd.DataFrame(
        {
            "record_id": holdout_df["record_id"],
            "prediction": preds.round(4),
        }
    )

    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(predictions_path, index=False)
    return predictions_path


def main() -> None:
    """Run holdout prediction pipeline from repository root."""
    params = load_params(ROOT / "params.yaml")
    out_path = predict_holdout(params=params, root_dir=ROOT)
    df = pd.read_csv(out_path)
    print(f"Saved {len(df)} holdout predictions to {out_path}")
    print("Columns:", list(df.columns))


if __name__ == "__main__":
    main()
