import json
from src.mp092.json_logging import log_prediction


def test_log_prediction_outputs_valid_json(capsys):
    log_prediction(8.45, "v1")

    output = capsys.readouterr().out.strip()
    log_entry = json.loads(output)

    assert log_entry["event"] == "prediction"
    assert log_entry["status"] == "success"
    assert log_entry["model_version"] == "v1"
    assert log_entry["prediction"] == 8.45
    assert "timestamp" in log_entry
