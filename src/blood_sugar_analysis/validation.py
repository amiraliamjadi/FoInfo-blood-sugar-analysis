"""Strict validation and canonical cleaning for measurement CSV files."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import GROUPS, MEASUREMENT_COLUMNS, MEASUREMENT_TIMES, METADATA_COLUMNS


class DataValidationError(ValueError):
    """Raised when input data violates the experiment schema."""


_NUMERIC_RANGES = {
    "age_years": (18, 80),
    "bmi_kg_m2": (15, 50),
    "meal_carbohydrates_g": (1, 200),
    "exercise_minutes_24h": (0, 300),
    "sleep_hours": (0, 14),
    "glucose_mg_dl": (40, 400),
}


def validate_and_clean(data: pd.DataFrame) -> pd.DataFrame:
    """Validate input and return a typed, sorted copy without imputation."""

    missing = [column for column in MEASUREMENT_COLUMNS if column not in data.columns]
    if missing:
        raise DataValidationError(f"Missing required columns: {', '.join(missing)}")

    cleaned = data.loc[:, MEASUREMENT_COLUMNS].copy()
    if cleaned.isna().any().any():
        columns = cleaned.columns[cleaned.isna().any()].tolist()
        raise DataValidationError(f"Missing values found in: {', '.join(columns)}")

    numeric_columns = (*_NUMERIC_RANGES, "time_min")
    for column in numeric_columns:
        try:
            cleaned[column] = pd.to_numeric(cleaned[column], errors="raise")
        except (TypeError, ValueError) as error:
            raise DataValidationError(f"Column {column} must be numeric") from error
        if not np.isfinite(cleaned[column]).all():
            raise DataValidationError(f"Column {column} contains non-finite values")

    for column, (minimum, maximum) in _NUMERIC_RANGES.items():
        invalid = ~cleaned[column].between(minimum, maximum, inclusive="both")
        if invalid.any():
            raise DataValidationError(
                f"Column {column} must be between {minimum} and {maximum}"
            )

    for column in ("age_years", "meal_carbohydrates_g", "exercise_minutes_24h", "time_min"):
        if (cleaned[column] % 1 != 0).any():
            raise DataValidationError(f"Column {column} must contain whole numbers")
    if not (cleaned["meal_carbohydrates_g"] == 75).all():
        raise DataValidationError(
            "meal_carbohydrates_g must be 75 for the standardized-meal protocol"
        )

    cleaned["patient_id"] = cleaned["patient_id"].astype(str).str.strip()
    cleaned["sex"] = cleaned["sex"].astype(str).str.strip()
    cleaned["ground_truth_group"] = cleaned["ground_truth_group"].astype(str).str.strip()
    if (cleaned["patient_id"] == "").any():
        raise DataValidationError("patient_id cannot be empty")
    if not set(cleaned["sex"]).issubset({"Female", "Male"}):
        raise DataValidationError("sex must contain only Female or Male")
    if not set(cleaned["ground_truth_group"]).issubset(GROUPS):
        raise DataValidationError(f"Unknown ground_truth_group; allowed values: {GROUPS}")

    duplicate = cleaned.duplicated(["patient_id", "time_min"])
    if duplicate.any():
        raise DataValidationError("Duplicate patient_id/time_min measurements found")

    expected_times = set(MEASUREMENT_TIMES)
    for patient_id, patient in cleaned.groupby("patient_id", sort=False):
        times = set(patient["time_min"].astype(int))
        if times != expected_times or len(patient) != len(expected_times):
            raise DataValidationError(
                f"Patient {patient_id} must have exactly times {MEASUREMENT_TIMES}"
            )
        for column in METADATA_COLUMNS[1:]:
            if patient[column].nunique(dropna=False) != 1:
                raise DataValidationError(
                    f"Patient {patient_id} has inconsistent metadata in {column}"
                )

    cleaned["age_years"] = cleaned["age_years"].astype(int)
    cleaned["exercise_minutes_24h"] = cleaned["exercise_minutes_24h"].astype(int)
    cleaned["meal_carbohydrates_g"] = cleaned["meal_carbohydrates_g"].astype(int)
    cleaned["time_min"] = cleaned["time_min"].astype(int)
    cleaned = cleaned.sort_values(["patient_id", "time_min"], kind="stable").reset_index(drop=True)
    return cleaned
