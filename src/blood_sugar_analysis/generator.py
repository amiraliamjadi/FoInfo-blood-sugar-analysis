"""Reproducible generation of biologically plausible synthetic measurements."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from .schema import GROUPS, MEASUREMENT_COLUMNS, MEASUREMENT_TIMES

DEFAULT_GROUP_COUNTS = {
    "Healthy": 27,
    "Prediabetes-like": 12,
    "Diabetes-like": 6,
}

_PROFILES = {
    "Healthy": {
        "age": (38, 12, 18, 70),
        "bmi": (23.5, 3.0, 18, 32),
        "sleep": (7.3, 0.8, 5.0, 9.5),
        "exercise": (52, 30, 0, 160),
        "fasting": (87, 6.0, 72, 99),
        "rise": (48, 11, 25, 75),
        "recovery": (0.18, 0.08, 0.02, 0.38),
        "peak_probs": (0.70, 0.30, 0.00),
    },
    "Prediabetes-like": {
        "age": (50, 11, 25, 76),
        "bmi": (29.0, 3.5, 21, 39),
        "sleep": (6.8, 0.9, 4.5, 9.0),
        "exercise": (36, 28, 0, 140),
        "fasting": (108, 9.0, 90, 125),
        "rise": (72, 15, 38, 112),
        "recovery": (0.48, 0.10, 0.28, 0.72),
        "peak_probs": (0.15, 0.75, 0.10),
    },
    "Diabetes-like": {
        "age": (57, 10, 30, 80),
        "bmi": (32.0, 4.2, 23, 45),
        "sleep": (6.4, 0.9, 4.0, 8.5),
        "exercise": (25, 24, 0, 120),
        "fasting": (139, 17, 105, 180),
        "rise": (108, 24, 65, 168),
        "recovery": (0.76, 0.11, 0.50, 0.94),
        "peak_probs": (0.05, 0.60, 0.35),
    },
}


def _sample_clipped(rng: np.random.Generator, spec: tuple[float, ...]) -> float:
    mean, standard_deviation, minimum, maximum = spec
    return float(np.clip(rng.normal(mean, standard_deviation), minimum, maximum))


def _validate_group_counts(group_counts: Mapping[str, int]) -> dict[str, int]:
    if set(group_counts) != set(GROUPS):
        raise ValueError(f"group_counts must contain exactly: {', '.join(GROUPS)}")
    normalized = {group: int(group_counts[group]) for group in GROUPS}
    if any(count < 1 for count in normalized.values()):
        raise ValueError("Every group count must be at least one")
    return normalized


def generate_dataset(
    group_counts: Mapping[str, int] | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate long-format synthetic meal-response data.

    The ground-truth label is included for later evaluation, but analysis and
    classification functions intentionally do not consume it.
    """

    counts = _validate_group_counts(group_counts or DEFAULT_GROUP_COUNTS)
    rng = np.random.default_rng(seed)
    assigned_groups = [group for group in GROUPS for _ in range(counts[group])]
    rng.shuffle(assigned_groups)

    sexes = np.array(["Female", "Male"] * ((len(assigned_groups) + 1) // 2))[
        : len(assigned_groups)
    ]
    rng.shuffle(sexes)
    rows: list[dict[str, object]] = []

    for index, (group, sex) in enumerate(zip(assigned_groups, sexes, strict=True), start=1):
        profile = _PROFILES[group]
        age = int(round(_sample_clipped(rng, profile["age"])))
        bmi = _sample_clipped(rng, profile["bmi"])
        sleep = _sample_clipped(rng, profile["sleep"])
        exercise = int(round(_sample_clipped(rng, profile["exercise"])))

        # Small covariate effects create plausible associations without making
        # metadata deterministically reveal the simulated group.
        fasting_shift = 0.10 * (age - 45) + 0.20 * (bmi - 27) - 0.02 * (exercise - 35)
        rise_shift = (
            0.12 * (age - 45)
            + 0.30 * (bmi - 27)
            - 0.025 * (exercise - 35)
            - 1.2 * (sleep - 7)
        )
        fasting = _sample_clipped(rng, profile["fasting"]) + fasting_shift
        rise = _sample_clipped(rng, profile["rise"]) + rise_shift
        recovery_fraction = _sample_clipped(rng, profile["recovery"])
        peak_time = int(rng.choice((30, 60, 120), p=profile["peak_probs"]))

        if peak_time == 30:
            fractions = (0.0, 1.0, 0.66, recovery_fraction)
        elif peak_time == 60:
            fractions = (0.0, 0.62, 1.0, recovery_fraction)
        else:
            fractions = (0.0, 0.43, 0.78, 1.0)

        glucose_values = []
        for time, fraction in zip(MEASUREMENT_TIMES, fractions, strict=True):
            noise = 0.0 if time == 0 else rng.normal(0, 3.0)
            glucose_values.append(float(np.clip(fasting + rise * fraction + noise, 55, 320)))

        patient_id = f"P{index:03d}"
        for time, glucose in zip(MEASUREMENT_TIMES, glucose_values, strict=True):
            rows.append(
                {
                    "patient_id": patient_id,
                    "age_years": age,
                    "sex": str(sex),
                    "bmi_kg_m2": round(bmi, 1),
                    "ground_truth_group": group,
                    "meal_carbohydrates_g": 75,
                    "exercise_minutes_24h": exercise,
                    "sleep_hours": round(sleep, 1),
                    "time_min": time,
                    "glucose_mg_dl": round(glucose, 1),
                }
            )

    return pd.DataFrame(rows, columns=MEASUREMENT_COLUMNS)

