from __future__ import annotations

import pandas as pd
import pytest

from blood_sugar_analysis import DataValidationError, generate_dataset, validate_and_clean


def test_valid_data_is_typed_and_sorted() -> None:
    shuffled = generate_dataset().sample(frac=1, random_state=5)
    cleaned = validate_and_clean(shuffled)

    assert cleaned.iloc[0]["patient_id"] == "P001"
    assert cleaned.iloc[:4]["time_min"].tolist() == [0, 30, 60, 120]
    assert pd.api.types.is_integer_dtype(cleaned["time_min"])


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda data: data.drop(columns="sleep_hours"), "Missing required columns"),
        (lambda data: data.drop(index=0), "must have exactly times"),
        (
            lambda data: pd.concat([data, data.iloc[[0]]], ignore_index=True),
            "Duplicate patient_id/time_min",
        ),
        (
            lambda data: data.assign(
                glucose_mg_dl=data["glucose_mg_dl"].mask(data.index == 0, 500)
            ),
            "glucose_mg_dl must be between",
        ),
        (
            lambda data: data.assign(meal_carbohydrates_g=50),
            "must be 75",
        ),
        (
            lambda data: data.assign(
                age_years=data["age_years"].mask(data.index == 0, 38.5)
            ),
            "must contain whole numbers",
        ),
    ],
)
def test_invalid_data_is_rejected(mutation, message: str) -> None:
    with pytest.raises(DataValidationError, match=message):
        validate_and_clean(mutation(generate_dataset()))


def test_inconsistent_patient_metadata_is_rejected() -> None:
    data = generate_dataset()
    data.loc[1, "sleep_hours"] += 1

    with pytest.raises(DataValidationError, match="inconsistent metadata"):
        validate_and_clean(data)
