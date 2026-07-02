from __future__ import annotations

from blood_sugar_analysis.analysis import calculate_patient_metrics, classify_responses
from blood_sugar_analysis.evaluation import evaluate_predictions
from blood_sugar_analysis.generator import generate_dataset
from blood_sugar_analysis.validation import validate_and_clean


def test_default_cohort_meets_classification_targets() -> None:
    measurements = validate_and_clean(generate_dataset(seed=42))
    metrics = calculate_patient_metrics(
        measurements[["patient_id", "time_min", "glucose_mg_dl"]]
    )
    classified = classify_responses(metrics)
    confusion, scores, class_scores = evaluate_predictions(classified, measurements)

    assert confusion.to_numpy().sum() == 45
    assert scores["accuracy"] >= 0.75
    assert scores["balanced_accuracy"] >= 0.65
    assert set(class_scores["group"]) == {
        "Healthy",
        "Prediabetes-like",
        "Diabetes-like",
    }

