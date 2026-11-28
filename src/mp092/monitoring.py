
"""MP092 data drift monitoring and model comparison."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error

ROOT = Path(__file__).resolve().parents[2]


def load_params():
    with (ROOT / "params.yaml").open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def calculate_psi(reference, current, bins=10):
    reference = pd.to_numeric(reference, errors="coerce").to_numpy(dtype=float)
    current = pd.to_numeric(current, errors="coerce").to_numpy(dtype=float)

    valid_reference = reference[~np.isnan(reference)]

    if len(valid_reference) == 0:
        return 0.0

    edges = np.unique(
        np.nanquantile(valid_reference, np.linspace(0, 1, bins + 1))
    )

    if len(edges) == 1:
        reference_bins = np.zeros(len(reference), dtype=int)
        current_bins = np.zeros(len(current), dtype=int)
        number_of_bins = 1
    else:
        number_of_bins = len(edges) - 1
        reference_bins = np.digitize(
            reference, edges[1:-1]
        )
        current_bins = np.digitize(
            current, edges[1:-1]
        )

    # Keep missing values in a separate bin.
    reference_bins[np.isnan(reference)] = number_of_bins
    current_bins[np.isnan(current)] = number_of_bins

    reference_counts = np.bincount(
        reference_bins, minlength=number_of_bins + 1
    )
    current_counts = np.bincount(
        current_bins, minlength=number_of_bins + 1
    )

    reference_pct = reference_counts / len(reference)
    current_pct = current_counts / len(current)

    epsilon = 0.000001
    reference_pct = np.maximum(reference_pct, epsilon)
    current_pct = np.maximum(current_pct, epsilon)

    psi = np.sum(
        (current_pct - reference_pct)
        * np.log(current_pct / reference_pct)
    )

    return float(psi)


def main():
    params = load_params()

    data_cfg = params["data"]
    outputs_cfg = params["outputs"]

    numeric_features = data_cfg["numeric_features"]
    categorical_features = data_cfg["categorical_features"]
    features = numeric_features + categorical_features
    target = data_cfg["target"]

    train_path = ROOT / data_cfg["cleaned_train"]
    later_path = ROOT / "data/processed/later_clean.csv"
    model_path = ROOT / outputs_cfg["model_path"]
    findings_path = ROOT / outputs_cfg["findings_path"]

    train = pd.read_csv(train_path)
    later = pd.read_csv(later_path)

    v1_model = joblib.load(model_path)

    print("\n========== MP092 MONITORING ==========")

    # 1. PSI drift monitoring
    print("\n1. POPULATION STABILITY INDEX")

    psi_results = {}

    for feature in numeric_features:
        psi = calculate_psi(
            train[feature],
            later[feature],
            bins=10
        )
        psi_results[feature] = psi
        print(f"{feature}: {psi:.6f}")

    most_drifted = max(psi_results, key=psi_results.get)

    print("Most drifted feature:", most_drifted)

    # 2. V1 MAE by team on the complete later dataset
    print("\n2. V1 MAE BY TEAM")

    X_later = later[features]
    y_later = later[target]

    later_predictions = v1_model.predict(X_later)

    later["v1_prediction"] = later_predictions

    mae_by_group = {}

    for team, group in later.groupby("team"):
        mae = mean_absolute_error(
            group[target],
            group["v1_prediction"]
        )
        mae_by_group[team] = float(mae)
        print(f"{team}: {mae:.6f}")

    worst_group = max(mae_by_group, key=mae_by_group.get)

    print("Worst-served group:", worst_group)

    # 3. Sort later dataset chronologically
    later = later.sort_values(
        "date",
        kind="mergesort"
    ).reset_index(drop=True)

    split_index = int(len(later) * 0.70)

    later_train = later.iloc[:split_index].copy()
    later_check = later.iloc[split_index:].copy()

    print("\n3. CHRONOLOGICAL SPLIT")
    print("V2 training records:", len(later_train))
    print("Final evaluation records:", len(later_check))

    # 4. Train V2 using original training + first 70% later
    combined_train = pd.concat(
        [train, later_train],
        ignore_index=True
    )

    X_v2_train = combined_train[features]
    y_v2_train = combined_train[target]

    v2_model = clone(v1_model)
    v2_model.fit(X_v2_train, y_v2_train)

    # 5. Compare V1 and V2 on final 30%
    X_check = later_check[features]
    y_check = later_check[target]

    v1_check_predictions = v1_model.predict(X_check)
    v2_check_predictions = v2_model.predict(X_check)

    mae_v1 = float(
        mean_absolute_error(y_check, v1_check_predictions)
    )

    mae_v2 = float(
        mean_absolute_error(y_check, v2_check_predictions)
    )

    print("\n4. MODEL COMPARISON")
    print(f"V1 MAE: {mae_v1:.6f}")
    print(f"V2 MAE: {mae_v2:.6f}")
    print(f"Required V2 MAE: {0.85 * mae_v1:.6f}")

    # 6. Promotion decision (no automatic registry changes)
    if mae_v2 <= 0.85 * mae_v1:
        decision = "v2_candidate_ready_for_review"

        candidate_path = ROOT / "models/model_v2_candidate.joblib"
        candidate_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(v2_model, candidate_path)

        print("\nV2 meets the promotion threshold.")
        print("Candidate saved:", candidate_path)
        print("Coordinate registry promotion with Shermin.")
    else:
        decision = "retain_v1"
        print("\nV2 does not meet the promotion threshold.")
        print("Keep V1 as champion.")

    # 7. Update findings.yaml
    with findings_path.open("r", encoding="utf-8") as file:
        findings = yaml.safe_load(file)

    monitoring = findings.setdefault("monitoring", {})

    monitoring["psi"] = psi_results
    monitoring["most_drifted_feature"] = most_drifted
    monitoring["mae_by_group"] = mae_by_group
    monitoring["worst_served_group"] = worst_group
    monitoring["mae_v1_on_check"] = mae_v1
    monitoring["mae_v2_on_check"] = mae_v2
    monitoring["decision"] = decision

    with findings_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(
            findings,
            file,
            sort_keys=False,
            allow_unicode=True
        )

    print("\n5. FINDINGS UPDATED")
    print("File:", findings_path)
    print("\n========== MONITORING COMPLETE ==========")


if __name__ == "__main__":
    main()
