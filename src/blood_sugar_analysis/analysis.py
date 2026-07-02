"""Patient-level metrics, educational classification, and review flags."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import MEASUREMENT_TIMES

METRIC_COLUMNS = (
    "patient_id",
    "fasting_glucose",
    "glucose_120min",
    "minimum_glucose",
    "peak_glucose",
    "time_to_peak_min",
    "glucose_increase",
    "absolute_recovery",
    "recovery_percent",
    "average_glucose",
    "glucose_variability",
    "auc_total_mg_dl_min",
    "auc_incremental_mg_dl_min",
)


def calculate_patient_metrics(measurements: pd.DataFrame) -> pd.DataFrame:
    """Calculate metrics from measurements without accessing ground truth."""

    required = {"patient_id", "time_min", "glucose_mg_dl"}
    missing = required - set(measurements.columns)
    if missing:
        raise ValueError(f"Missing metric input columns: {', '.join(sorted(missing))}")

    rows: list[dict[str, float | int | str]] = []
    for patient_id, patient in measurements.groupby("patient_id", sort=True):
        patient = patient.sort_values("time_min")
        times = patient["time_min"].to_numpy(dtype=float)
        glucose = patient["glucose_mg_dl"].to_numpy(dtype=float)
        if tuple(times.astype(int)) != MEASUREMENT_TIMES:
            raise ValueError(f"Patient {patient_id} does not have the required time points")

        fasting = float(glucose[0])
        peak_index = int(np.argmax(glucose))
        peak = float(glucose[peak_index])
        increase = peak - fasting
        recovery = peak - float(glucose[-1])
        recovery_percent = recovery / increase * 100 if increase > 0 else np.nan
        incremental = np.maximum(glucose - fasting, 0)
        rows.append(
            {
                "patient_id": patient_id,
                "fasting_glucose": fasting,
                "glucose_120min": float(glucose[-1]),
                "minimum_glucose": float(np.min(glucose)),
                "peak_glucose": peak,
                "time_to_peak_min": int(times[peak_index]),
                "glucose_increase": increase,
                "absolute_recovery": recovery,
                "recovery_percent": recovery_percent,
                "average_glucose": float(np.mean(glucose)),
                "glucose_variability": float(np.std(glucose, ddof=0)),
                "auc_total_mg_dl_min": float(
                    np.sum((glucose[:-1] + glucose[1:]) * 0.5 * np.diff(times))
                ),
                "auc_incremental_mg_dl_min": float(
                    np.sum((incremental[:-1] + incremental[1:]) * 0.5 * np.diff(times))
                ),
            }
        )
    return pd.DataFrame(rows, columns=METRIC_COLUMNS)


def classify_responses(metrics: pd.DataFrame) -> pd.DataFrame:
    """Apply transparent educational response rules and review flags."""

    required = set(METRIC_COLUMNS)
    missing = required - set(metrics.columns)
    if missing:
        raise ValueError(f"Missing classification input columns: {', '.join(sorted(missing))}")
    if "ground_truth_group" in metrics.columns:
        raise ValueError("Ground truth must not be supplied to classify_responses")

    result = metrics.copy()
    diabetes = (result["fasting_glucose"] >= 126) | (result["glucose_120min"] >= 200)
    prediabetes = (
        ((result["fasting_glucose"] >= 100) & (result["fasting_glucose"] < 126))
        | ((result["glucose_120min"] >= 140) & (result["glucose_120min"] < 200))
    )
    result["predicted_group"] = np.select(
        [diabetes, prediabetes],
        ["Diabetes-like", "Prediabetes-like"],
        default="Healthy",
    )
    result["flag_low_glucose"] = result["minimum_glucose"] < 70
    result["flag_very_high_glucose"] = result["peak_glucose"] >= 250
    result["flag_large_increase"] = result["glucose_increase"] >= 100
    result["flag_delayed_peak"] = result["time_to_peak_min"] == 120
    result["flag_poor_recovery"] = result["recovery_percent"].fillna(-np.inf) < 25
    result["flag_no_positive_response"] = result["glucose_increase"] <= 0
    flag_columns = [column for column in result if column.startswith("flag_")]
    result["requires_review"] = (result["predicted_group"] != "Healthy") | result[
        flag_columns
    ].any(axis=1)
    return result
