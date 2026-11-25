"""Unit tests for data quality checks using synthetic in-memory DataFrames."""

import pandas as pd

from src.mp092.data_checks import run_data_checks


def _make_sample_datasets():
    """Create small synthetic train, later, and holdout DataFrames without CSV files."""
    train = pd.DataFrame(
        {
            "record_id": ["R001", "R002", "R003", "R004", "R005", "R006"],
            "date": [
                "2026-01-01",
                "2026-01-05",
                "2026-01-10",
                "2026-01-15",
                "2026-01-20",
                "2026-01-25",
            ],
            "queue_wait_sec": [40, 80, 120, 160, 200, 240],
            "agent_exp_months": [24, 900, 36, 720, 30, 1080],
            "previous_calls": [0, 1, 2, 1, 3, 2],
            "issue_count": [2, -999, 3, 1, -999, 4],
            "hour": [9, 10, 11, 14, 15, 16],
            "caller_age": [28, 35, 42, 31, 49, 53],
            "language": ["hindi", "english", "regional", "hindi", "english", "regional"],
            "team": [
                "Team Alpha",
                "Team Gamma",
                "Team Beta",
                "Team Gamma",
                "Team Alpha",
                "Team Gamma",
            ],
            "duration_from_phone_bill": [6.1, 8.0, 10.2, 12.1, 14.0, 16.2],
            "handle_min": [6.0, 8.0, 10.0, 12.0, 14.0, 16.0],
        }
    )

    later = pd.DataFrame(
        {
            "record_id": ["L001", "L002", "L003"],
            "date": ["2026-07-01", "2026-07-02", "2026-07-03"],
            "queue_wait_sec": [50, 90, 130],
            "agent_exp_months": [24, 30, 36],
            "previous_calls": [1, 0, 2],
            "issue_count": [2, 1, 3],
            "hour": [10, 11, 12],
            "caller_age": [30, 40, 50],
            "language": ["hindi", "english", "regional"],
            "team": ["Team Alpha", "Team Gamma", "Team Beta"],
            "handle_min": [7.0, 9.0, 11.0],
        }
    )

    holdout = train.drop(
        columns=["duration_from_phone_bill", "handle_min"]
    ).copy()

    return train, later, holdout


def test_leaking_column_is_detected():
    train, later, holdout = _make_sample_datasets()
    findings = run_data_checks(train, later, holdout, verbose=False)

    assert any(
        item["column"] == "duration_from_phone_bill"
        for item in findings["leaking_column"]
    )


def test_gamma_unit_mixup_is_detected():
    train, later, holdout = _make_sample_datasets()
    findings = run_data_checks(train, later, holdout, verbose=False)

    assert any(
        item["column"] == "agent_exp_months"
        and item["group"] == "Team Gamma"
        and item["factor"] == 30
        for item in findings["unit_mixup"]
    )


def test_sentinel_value_is_detected():
    train, later, holdout = _make_sample_datasets()
    findings = run_data_checks(train, later, holdout, verbose=False)

    assert any(
        item["column"] == "issue_count"
        and item["value"] == -999
        and item["count"] == 2
        for item in findings["sentinel_value"]
    )


def test_duplicate_rows_detection():
    train, later, holdout = _make_sample_datasets()
    clean_findings = run_data_checks(train, later, holdout, verbose=False)
    assert clean_findings["duplicate_rows"] == 0

    with_dup = pd.concat([train, train.iloc[[0]]], ignore_index=True)
    dup_findings = run_data_checks(with_dup, later, holdout, verbose=False)
    assert dup_findings["duplicate_rows"] == 1


def test_stuck_sensor_detection():
    train, later, holdout = _make_sample_datasets()
    clean_findings = run_data_checks(train, later, holdout, verbose=False)
    assert clean_findings["stuck_sensor"] == []

    stuck = train.copy()
    stuck["queue_wait_sec"] = 100
    stuck_findings = run_data_checks(stuck, later, holdout, verbose=False)
    assert any(
        item["column"] == "queue_wait_sec" and item["duration_days"] >= 14
        for item in stuck_findings["stuck_sensor"]
    )


def test_target_typos_detection():
    train, later, holdout = _make_sample_datasets()
    clean_findings = run_data_checks(train, later, holdout, verbose=False)
    assert clean_findings["target_typos"] == []

    with_typo = train.copy()
    with_typo.loc[0, "handle_min"] = 150.0
    typo_findings = run_data_checks(with_typo, later, holdout, verbose=False)
    assert len(typo_findings["target_typos"]) == 1
    assert typo_findings["target_typos"][0]["record_id"] == "R001"


def test_spelling_variants_detection():
    train, later, holdout = _make_sample_datasets()
    clean_findings = run_data_checks(train, later, holdout, verbose=False)
    assert clean_findings["spelling_variants"] == []

    with_variant = train.copy()
    with_variant.loc[0, "language"] = "Hindi "
    variant_findings = run_data_checks(with_variant, later, holdout, verbose=False)
    assert len(variant_findings["spelling_variants"]) == 1
    assert variant_findings["spelling_variants"][0]["column"] == "language"
    assert variant_findings["spelling_variants"][0]["true_levels"] == 3
