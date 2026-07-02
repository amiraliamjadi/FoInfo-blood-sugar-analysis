"""Evaluation helpers that join predictions to hidden simulated labels."""

from __future__ import annotations

import pandas as pd

from .schema import GROUPS


def evaluate_predictions(
    classified_metrics: pd.DataFrame, measurements: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, float], pd.DataFrame]:
    """Return confusion matrix, aggregate scores, and per-class scores."""

    truth = measurements[["patient_id", "ground_truth_group"]].drop_duplicates("patient_id")
    evaluation = classified_metrics[["patient_id", "predicted_group"]].merge(
        truth, on="patient_id", validate="one_to_one"
    )
    confusion = pd.crosstab(
        evaluation["ground_truth_group"],
        evaluation["predicted_group"],
    ).reindex(index=GROUPS, columns=GROUPS, fill_value=0)
    confusion.index.name = "actual"
    confusion.columns.name = "predicted"

    total = int(confusion.to_numpy().sum())
    correct = sum(int(confusion.loc[group, group]) for group in GROUPS)
    rows = []
    recalls = []
    for group in GROUPS:
        true_positive = int(confusion.loc[group, group])
        actual_total = int(confusion.loc[group].sum())
        predicted_total = int(confusion[group].sum())
        precision = true_positive / predicted_total if predicted_total else 0.0
        recall = true_positive / actual_total if actual_total else 0.0
        recalls.append(recall)
        rows.append({"group": group, "precision": precision, "recall": recall})

    scores = {
        "accuracy": correct / total if total else 0.0,
        "balanced_accuracy": sum(recalls) / len(recalls),
    }
    return confusion, scores, pd.DataFrame(rows)

