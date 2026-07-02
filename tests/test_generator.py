from __future__ import annotations

import pandas as pd
import pytest

from blood_sugar_analysis.generator import DEFAULT_GROUP_COUNTS, generate_dataset


def test_default_dataset_shape_distribution_and_times() -> None:
    data = generate_dataset()

    assert data["patient_id"].nunique() == 45
    assert len(data) == 180
    patient_groups = data.drop_duplicates("patient_id")["ground_truth_group"]
    assert patient_groups.value_counts().to_dict() == DEFAULT_GROUP_COUNTS
    assert all(
        set(patient["time_min"]) == {0, 30, 60, 120}
        for _, patient in data.groupby("patient_id")
    )
    assert data["glucose_mg_dl"].between(55, 320).all()


def test_generation_is_reproducible_and_seed_changes_values() -> None:
    first = generate_dataset(seed=42)
    second = generate_dataset(seed=42)
    different = generate_dataset(seed=43)

    pd.testing.assert_frame_equal(first, second)
    assert not first.equals(different)


def test_groups_overlap_in_fasting_ranges() -> None:
    patients = generate_dataset().query("time_min == 0")
    healthy_max = patients.query("ground_truth_group == 'Healthy'")["glucose_mg_dl"].max()
    prediabetes_min = patients.query("ground_truth_group == 'Prediabetes-like'")[
        "glucose_mg_dl"
    ].min()
    diabetes_min = patients.query("ground_truth_group == 'Diabetes-like'")[
        "glucose_mg_dl"
    ].min()

    assert prediabetes_min <= healthy_max + 12
    assert diabetes_min < 150


def test_invalid_group_counts_are_rejected() -> None:
    with pytest.raises(ValueError, match="exactly"):
        generate_dataset({"Healthy": 4})

