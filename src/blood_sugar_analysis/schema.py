"""Shared dataset schema and domain constants."""

from __future__ import annotations

MEASUREMENT_TIMES = (0, 30, 60, 120)
GROUPS = ("Healthy", "Prediabetes-like", "Diabetes-like")

METADATA_COLUMNS = (
    "patient_id",
    "age_years",
    "sex",
    "bmi_kg_m2",
    "ground_truth_group",
    "meal_carbohydrates_g",
    "exercise_minutes_24h",
    "sleep_hours",
)

MEASUREMENT_COLUMNS = METADATA_COLUMNS + ("time_min", "glucose_mg_dl")

DISCLAIMER = (
    "This report uses artificial data for education and software demonstration. "
    "Its response categories are not medical diagnoses. A standardized mixed meal "
    "is not equivalent to a clinical oral glucose tolerance test; real results must "
    "be interpreted by qualified healthcare professionals using validated tests."
)

