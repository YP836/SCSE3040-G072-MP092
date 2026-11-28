from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.mp092.json_logging import log_prediction

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "model.joblib"

NUMERIC_FEATURES = [
    "queue_wait_sec",
    "agent_exp_months",
    "previous_calls",
    "issue_count",
    "hour",
    "caller_age",
]

CATEGORICAL_FEATURES = ["language", "team"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

app = FastAPI(
    title="MP092 Helpline Prediction API",
    version="1.0.0",
)

model = joblib.load(MODEL_PATH)


class PredictionInput(BaseModel):
    queue_wait_sec: float = Field(ge=0)
    agent_exp_months: float = Field(ge=0)
    previous_calls: float = Field(ge=0)
    issue_count: float = Field(ge=0)
    hour: int = Field(ge=0, le=23)
    caller_age: float = Field(gt=0)
    language: str = Field(min_length=1)
    team: str = Field(min_length=1)


class PredictionOutput(BaseModel):
    prediction: float
    unit: Literal["minutes"] = "minutes"


@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictionOutput)
def predict(data: PredictionInput):
    try:
        input_data = pd.DataFrame(
            [data.model_dump()],
            columns=FEATURES,
        )
        prediction = float(model.predict(input_data)[0])
        log_prediction(prediction, model_version="model.joblib")

        return {"prediction": round(prediction, 4)}

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed",
        )
