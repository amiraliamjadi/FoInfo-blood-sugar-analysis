"""End-to-end orchestration for generation and analysis."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from .analysis import calculate_patient_metrics, classify_responses
from .evaluation import evaluate_predictions
from .generator import generate_dataset
from .reporting import generate_overall_report, generate_patient_reports
from .validation import validate_and_clean
from .visualization import create_visualizations


def write_generated_dataset(
    output_path: str | Path,
    group_counts: Mapping[str, int] | None = None,
    seed: int = 42,
) -> Path:
    """Generate and save a reproducible raw CSV."""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    generate_dataset(group_counts=group_counts, seed=seed).to_csv(output, index=False)
    return output


def analyze_dataset(input_path: str | Path, output_dir: str | Path) -> dict[str, Path]:
    """Validate a CSV and produce all tabular, visual, and report artifacts."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    cleaned = validate_and_clean(pd.read_csv(input_path))
    metrics = calculate_patient_metrics(
        cleaned[["patient_id", "time_min", "glucose_mg_dl"]]
    )
    classified = classify_responses(metrics)
    confusion, scores, class_scores = evaluate_predictions(classified, cleaned)

    cleaned_path = output / "cleaned_measurements.csv"
    metrics_path = output / "patient_metrics.csv"
    cleaned.to_csv(cleaned_path, index=False)
    classified.to_csv(metrics_path, index=False)

    figures_dir = output / "figures"
    create_visualizations(cleaned, classified, confusion, figures_dir)
    patient_reports_dir = output / "reports" / "patients"
    generate_patient_reports(cleaned, classified, patient_reports_dir)
    overall_report = generate_overall_report(
        cleaned,
        classified,
        confusion,
        scores,
        class_scores,
        output / "reports" / "overall_report.md",
    )
    return {
        "cleaned_measurements": cleaned_path,
        "patient_metrics": metrics_path,
        "figures": figures_dir,
        "patient_reports": patient_reports_dir,
        "overall_report": overall_report,
    }


def run_all(
    raw_path: str | Path,
    output_dir: str | Path,
    group_counts: Mapping[str, int] | None = None,
    seed: int = 42,
) -> dict[str, Path]:
    """Generate a raw CSV and immediately run the complete analysis."""

    write_generated_dataset(raw_path, group_counts=group_counts, seed=seed)
    return analyze_dataset(raw_path, output_dir)

