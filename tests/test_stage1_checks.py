import numpy as np
import pandas as pd
import pytest

from src.data_checks import (
    check_duplicates,
    check_potential_leakage,
    check_roof_type_variants,
    check_sentinel_values,
    check_stuck_sensor,
    check_target_anomalies,
    check_unit_inconsistency,
)


def sample_data():
    return pd.DataFrame(
        {
            "record_id": ["R1", "R2", "R3", "R3"],
            "date": ["2026-01-01"] * 4,
            "meter_reading_kwh": [10.0, 20.0, 30.0, 30.0],
            "energy_kwh": [105.0, 20.0, 30.0, 30.0],
            "dust_days": [9999, 5, 10, 10],
            "roof_type": ["TIN", " tin ", "FLAT", "fla."],
        }
    )


def test_sentinel_values():
    df = sample_data()
    result = check_sentinel_values(df, df)

    assert result["datasets"]["train"]["count"] == 1
    assert result["datasets"]["later"]["count"] == 1


def test_duplicates():
    df = pd.DataFrame(
        {
            "record_id": ["R1", "R1"],
            "date": ["2026-01-01", "2026-01-01"],
            "meter_reading_kwh": [30.0, 30.0],
            "energy_kwh": [30.0, 30.0],
            "dust_days": [10, 10],
            "roof_type": ["flat", "flat"],
        }
    )

    result = check_duplicates(df, df)

    assert result["train"]["duplicate_rows"] == 1
    assert result["train"]["duplicate_record_ids"] == 1


def test_target_anomalies():
    df = sample_data()
    result = check_target_anomalies(df, df)

    assert result["datasets"]["train"]["count"] == 1


def test_roof_type_normalization():
    df = sample_data()
    result = check_roof_type_variants(df, df)

    assert result["datasets"]["train"]["canonical_levels"] == 2
    assert result["datasets"]["train"]["unknown_values"] == []


def test_potential_leakage():
    df = pd.DataFrame(
        {
            "meter_reading_kwh": [10, 20, 30, 40, 50],
            "energy_kwh": [10, 20, 30, 40, 50],
        }
    )

    result = check_potential_leakage(df, df)

    assert result["datasets"]["train"]["potential_leakage"] is True
    assert result["datasets"]["later"]["potential_leakage"] is True


def test_stuck_sensor():
    dates = pd.date_range("2026-05-01", periods=7, freq="D")

    df = pd.DataFrame(
        {
            "date": [date for date in dates for _ in range(2)],
            "temp_c": [25.0] * 14,
        }
    )

    result = check_stuck_sensor(df)

    assert len(result["detected_periods"]) == 1

    period = result["detected_periods"][0]

    assert period["consecutive_days"] == 7
    assert period["temperature"] == 25.0
    assert period["total_rows"] == 14


def test_unit_inconsistency_screening():
    df = pd.DataFrame(
        {
            "panel_area_m2": [20.0, 30.0, 40.0],
            "sunshine_hours": [5.0, 8.0, 12.0],
            "temp_c": [25.0, 30.0, 35.0],
            "cloud_cover_pct": [20, 40, 60],
            "panel_age_yr": [2.0, 5.0, 8.0],
        }
    )

    invalid_df = df.copy()
    invalid_df.loc[0, "sunshine_hours"] = 30.0

    result = check_unit_inconsistency(df, invalid_df)

    assert result["datasets"]["train"]["screening_passed"] is True
    assert result["datasets"]["later"]["screening_passed"] is False
    assert result["datasets"]["later"]["out_of_range_values"]["sunshine_hours"]["count"] == 1


def unit_data():
    frame = pd.DataFrame({"area": np.repeat(["Old City", "New Colony", "Industrial"], 10)})
    frame["panel_area_m2"] = np.tile(np.linspace(20, 40, 10), 3)
    frame["dust_days"] = np.tile(np.arange(1, 11, dtype=float), 3)
    for column, value in {
        "sunshine_hours": 6.0,
        "temp_c": 25.0,
        "cloud_cover_pct": 20.0,
        "panel_age_yr": 5.0,
    }.items():
        frame[column] = value
    return frame


@pytest.mark.parametrize("factor", [10, 12, 60, 100, 1000, 0.1, 1 / 12])
def test_unit_conversion_is_derived_from_affected_area(factor):
    later = unit_data()
    train = later.copy()
    train.loc[train.area == "Old City", "panel_area_m2"] *= factor
    result = check_unit_inconsistency(train, later)
    assert result["confirmed_unit_mixup"] is True
    assert len(result["inferred_conversions"]) == 1
    evidence = result["inferred_conversions"][0]
    assert evidence["column"] == "panel_area_m2"
    assert evidence["group_value"] == "Old City"
    assert evidence["factor"] == pytest.approx(factor)


def test_legitimate_group_difference_is_not_a_unit_error():
    frame = unit_data()
    frame.loc[frame.area == "Industrial", "panel_area_m2"] *= 10
    result = check_unit_inconsistency(frame, frame)
    assert result["confirmed_unit_mixup"] is False
    assert result["inferred_conversions"] == []


def test_later_only_drift_is_not_a_training_unit_error():
    train = unit_data()
    later = train.copy()
    later.loc[later.area == "Old City", "panel_area_m2"] *= 10
    assert check_unit_inconsistency(train, later)["confirmed_unit_mixup"] is False


def test_sentinels_missing_values_and_small_groups_do_not_create_unit_errors():
    train = unit_data()
    train.loc[0, "dust_days"] = 9999
    train.loc[1, "panel_area_m2"] = np.nan
    later = unit_data()
    result = check_unit_inconsistency(train, later)
    assert result["confirmed_unit_mixup"] is False
    assert result["group_statistics"]["train"]["dust_days"]["Old City"]["count"] == 9
    small = later.iloc[[0, 10, 20]]
    assert check_unit_inconsistency(small, later)["inferred_conversions"] == []
