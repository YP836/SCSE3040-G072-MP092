import json
from datetime import datetime, timezone


def log_prediction(prediction, model_version="v1"):
    log_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": "prediction",
        "status": "success",
        "model_version": model_version,
        "prediction": float(prediction)
    }

    print(json.dumps(log_entry), flush=True)
