from __future__ import annotations

from pathlib import Path
import re
import string
from typing import Any

import numpy as np
import pandas as pd

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "raw"

TARGET = "handle_min"
DATE_COLUMN = "date"
GROUP_COLUMN = "team"
DEFAULT_SENTINELS = (-1, -999, 999, 9999)


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------


def normalize_text(value: Any) -> str:
    """Normalize text to identify spelling variations."""
    if pd.isna(value):
        return ""

    text = str(value).strip().lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", text)


def find_longest_runs(
    df: pd.DataFrame,
    column: str,
    date_column: str = DATE_COLUMN,
) -> pd.DataFrame:
    """Find consecutive equal readings after sorting by date."""
    dated = df[[date_column, column]].copy()
    dated[date_column] = pd.to_datetime(dated[date_column])
    dated = dated.sort_values(date_column).reset_index(drop=True)

    groups = dated[column].ne(dated[column].shift()).cumsum()

    runs = (
        dated.groupby(groups)
        .agg(
            value=(column, "first"),
            count=(column, "size"),
            start=(date_column, "min"),
            end=(date_column, "max"),
        )
        .reset_index(drop=True)
    )

    runs["duration_days"] = (runs["end"] - runs["start"]).dt.days
    return runs.sort_values(["duration_days", "count"], ascending=False)


# --------------------------------------------------
# DATA QUALITY CHECKS
# --------------------------------------------------


def check_leaking_columns(
    train: pd.DataFrame,
    holdout: pd.DataFrame,
    target: str = TARGET,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Detect columns absent from holdout that correlate strongly with target."""
    if verbose:
        print("\n1. LEAKING COLUMN")

    leaking_candidates: list[dict[str, Any]] = []
    for col in train.columns:
        if col == target or col in holdout.columns:
            continue
        if pd.api.types.is_numeric_dtype(train[col]):
            correlation = train[col].corr(train[target])
            if verbose:
                print(f"{col}: target correlation = {correlation:.6f}")
            if pd.notna(correlation) and abs(correlation) >= 0.95:
                leaking_candidates.append(
                    {"column": col, "correlation": float(correlation)}
                )

    if verbose:
        print("Detected leaking columns:", leaking_candidates)
    return leaking_candidates


def check_unit_mixup(
    train: pd.DataFrame,
    target: str = TARGET,
    group_column: str = GROUP_COLUMN,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Detect unit scale mismatches across team groups."""
    if verbose:
        print("\n2. UNIT MIXUP")

    unit_candidates: list[dict[str, Any]] = []
    for col in train.select_dtypes(include="number").columns:
        if col == target:
            continue

        if verbose:
            print(f"\nColumn: {col}")
            stats = train.groupby(group_column)[col].agg(
                ["min", "median", "mean", "max"]
            )
            print(stats)

        if col == "agent_exp_months":
            gamma = train.loc[train[group_column] == "Team Gamma", col].dropna()
            other = train.loc[train[group_column] != "Team Gamma", col].dropna()

            if len(gamma) and len(other) and other.median() != 0:
                ratio = gamma.median() / other.median()
                divisible_by_30 = bool(np.isclose(gamma % 30, 0).all())
                scaled_ratio = (gamma / 30).median() / other.median()

                if verbose:
                    print("Gamma/other median ratio:", ratio)
                    print("Gamma values divisible by 30:", divisible_by_30)
                    print("Ratio after dividing Gamma by 30:", scaled_ratio)

                if divisible_by_30 and 0.8 <= scaled_ratio <= 1.2:
                    unit_candidates.append(
                        {"column": col, "group": "Team Gamma", "factor": 30}
                    )

    if verbose:
        print("Detected unit mixups:", unit_candidates)
    return unit_candidates


def check_sentinel_values(
    train: pd.DataFrame,
    sentinels: tuple[int, ...] = DEFAULT_SENTINELS,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Detect sentinel placeholder numbers in numeric columns."""
    if verbose:
        print("\n3. SENTINEL VALUE")

    sentinel_findings: list[dict[str, Any]] = []
    for col in train.select_dtypes(include="number").columns:
        counts = train[col].value_counts()
        for value in sentinels:
            if value in counts.index:
                count = int(counts[value])
                if verbose:
                    print(f"{col}: sentinel {value}, count {count}")
                sentinel_findings.append(
                    {"column": col, "value": int(value), "count": count}
                )

    return sentinel_findings


def check_duplicate_rows(
    train: pd.DataFrame,
    verbose: bool = True,
) -> int:
    """Count exact duplicate rows in the training dataset."""
    if verbose:
        print("\n4. DUPLICATE ROWS")

    duplicates = int(train.duplicated().sum())
    if verbose:
        print("Extra duplicate rows:", duplicates)
    return duplicates


def check_stuck_sensor(
    train: pd.DataFrame,
    date_column: str = DATE_COLUMN,
    min_duration_days: int = 14,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Detect numeric columns stuck at a constant value across a multi-day span."""
    if verbose:
        print("\n5. STUCK SENSOR")

    stuck_findings: list[dict[str, Any]] = []
    dated_train = train.copy()
    dated_train[date_column] = pd.to_datetime(dated_train[date_column])

    for col in train.select_dtypes(include="number").columns:
        runs = find_longest_runs(dated_train, col, date_column=date_column)
        long_runs = runs[runs["duration_days"] >= min_duration_days]

        if not long_runs.empty:
            if verbose:
                print(f"\nPossible stuck sensor: {col}")
            for _, run in long_runs.iterrows():
                result = {
                    "column": col,
                    "value": run["value"],
                    "count": int(run["count"]),
                    "start": str(run["start"].date()),
                    "end": str(run["end"].date()),
                    "duration_days": int(run["duration_days"]),
                }
                if verbose:
                    print(result)
                stuck_findings.append(result)
        elif verbose and not runs.empty:
            longest = runs.iloc[0]
            print(
                f"{col}: no constant run lasting {min_duration_days} days. "
                f"Longest date span: {longest['duration_days']} days"
            )

    return stuck_findings


def check_target_typos(
    train: pd.DataFrame,
    target: str = TARGET,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Screen for 10x scale typos in the target column."""
    if verbose:
        print("\n6. TARGET TYPOS")

    target_series = train[target].dropna()
    sorted_target = target_series.sort_values()
    gaps = sorted_target.diff().dropna().sort_values(ascending=False)
    median_target = target_series.median()
    maximum_target = target_series.max()

    if verbose:
        print("\nLargest target gaps:")
        print(gaps.head(10))
        print("\nLargest 20 target values:")
        print(sorted_target.tail(20).to_list())
        print("\nTarget median:", median_target)
        print("Target maximum:", maximum_target)

    typo_mask = (train[target] >= 10 * median_target) & (
        (train[target] / 10) <= maximum_target
    )
    typo_candidates = train.loc[typo_mask, ["record_id", target]].copy()

    if verbose:
        print("\nPotential 10x target typo candidates:")
        print(typo_candidates.to_string(index=False))

    return typo_candidates.to_dict(orient="records")


def check_spelling_variants(
    train: pd.DataFrame,
    later: pd.DataFrame,
    date_column: str = DATE_COLUMN,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Compare categorical spellings in train against clean spellings in later."""
    if verbose:
        print("\n7. SPELLING VARIANTS")

    spelling_findings: list[dict[str, Any]] = []
    for col in train.select_dtypes(include=["object", "str"]).columns:
        if col in ["record_id", date_column] or col not in later.columns:
            continue

        if verbose:
            print(f"\nColumn: {col}")
            print("Training values:")
            print(train[col].value_counts(dropna=False))
            print("Later values:")
            print(later[col].value_counts(dropna=False))

        clean_lookup: dict[str, list[str]] = {}
        for value in later[col].dropna().unique():
            clean_lookup.setdefault(normalize_text(value), []).append(str(value))

        variants = []
        for value in train[col].dropna().unique():
            matching = clean_lookup.get(normalize_text(value), [])
            if matching and str(value) not in matching:
                variants.append(
                    {"variant": str(value), "correct_spelling": matching[0]}
                )

        if variants:
            spelling_findings.append(
                {
                    "column": col,
                    "variants": variants,
                    "true_levels": len(clean_lookup),
                }
            )
            if verbose:
                print("Possible spelling variants:", variants)

    return spelling_findings


def run_data_checks(
    train: pd.DataFrame,
    later: pd.DataFrame,
    holdout: pd.DataFrame,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run all seven data quality checks on the provided DataFrames."""
    if verbose:
        print("\n========== MP092 DATA QUALITY REPORT ==========")
        print("Training rows:", len(train))
        print("Later rows:", len(later))
        print("Holdout rows:", len(holdout))

    findings = {
        "leaking_column": check_leaking_columns(train, holdout, verbose=verbose),
        "unit_mixup": check_unit_mixup(train, verbose=verbose),
        "sentinel_value": check_sentinel_values(train, verbose=verbose),
        "duplicate_rows": check_duplicate_rows(train, verbose=verbose),
        "stuck_sensor": check_stuck_sensor(train, verbose=verbose),
        "target_typos": check_target_typos(train, verbose=verbose),
        "spelling_variants": check_spelling_variants(train, later, verbose=verbose),
    }

    if verbose:
        print("\n========== INVESTIGATION SUMMARY ==========")
        summary = {
            "1. leaking_column": len(findings["leaking_column"]) > 0,
            "2. unit_mixup": len(findings["unit_mixup"]) > 0,
            "3. sentinel_value": len(findings["sentinel_value"]) > 0,
            "4. duplicate_rows": findings["duplicate_rows"] > 0,
            "5. stuck_sensor": len(findings["stuck_sensor"]) > 0,
            "6. target_typos": len(findings["target_typos"]) > 0,
            "7. spelling_variants": len(findings["spelling_variants"]) > 0,
        }
        for name, present in summary.items():
            print(f"{name}: {'PRESENT' if present else 'ABSENT'}")
        print("\n========== END OF REPORT ==========")

    return findings


def main() -> dict[str, Any]:
    """Load raw CSV datasets and run all seven data quality checks."""
    train = pd.read_csv(DATA / "train.csv")
    later = pd.read_csv(DATA / "later.csv")
    holdout = pd.read_csv(DATA / "holdout_features.csv")
    return run_data_checks(train, later, holdout, verbose=True)


if __name__ == "__main__":
    main()
