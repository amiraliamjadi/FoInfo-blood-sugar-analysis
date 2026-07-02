from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from blood_sugar_analysis.analysis import calculate_patient_metrics, classify_responses


def _metric_input(glucose: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "patient_id": ["P001"] * 4,
            "time_min": [0, 30, 60, 120],
            "glucose_mg_dl": glucose,
        }
    )


def test_metrics_match_hand_calculated_curve() -> None:
    result = calculate_patient_metrics(_metric_input([90, 150, 130, 100])).iloc[0]

    assert result["fasting_glucose"] == 90
    assert result["peak_glucose"] == 150
    assert result["time_to_peak_min"] == 30
    assert result["glucose_increase"] == 60
    assert result["absolute_recovery"] == 50
    assert result["recovery_percent"] == pytest.approx(83.333333)
    assert result["average_glucose"] == 117.5
    assert result["glucose_variability"] == pytest.approx(np.std([90, 150, 130, 100]))
    assert result["auc_total_mg_dl_min"] == 14_700
    assert result["auc_incremental_mg_dl_min"] == 3_900


def test_peak_tie_uses_earliest_time() -> None:
    result = calculate_patient_metrics(_metric_input([90, 150, 150, 100])).iloc[0]
    assert result["time_to_peak_min"] == 30


@pytest.mark.parametrize(
    ("fasting", "at_120", "expected"),
    [
        (99.9, 139.9, "Healthy"),
        (100, 139, "Prediabetes-like"),
        (125, 199, "Prediabetes-like"),
        (125.9, 100, "Prediabetes-like"),
        (126, 100, "Diabetes-like"),
        (90, 140, "Prediabetes-like"),
        (90, 199, "Prediabetes-like"),
        (90, 199.9, "Prediabetes-like"),
        (90, 200, "Diabetes-like"),
    ],
)
def test_classification_boundaries(fasting: float, at_120: float, expected: str) -> None:
    metrics = calculate_patient_metrics(_metric_input([fasting, 160, 150, at_120]))
    result = classify_responses(metrics)
    assert result.iloc[0]["predicted_group"] == expected


def test_classifier_rejects_ground_truth() -> None:
    metrics = calculate_patient_metrics(_metric_input([90, 140, 120, 100]))
    metrics["ground_truth_group"] = "Healthy"
    with pytest.raises(ValueError, match="Ground truth"):
        classify_responses(metrics)
