"""Human-readable Markdown reporting."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .schema import DISCLAIMER, GROUPS


def _format(value: object, digits: int = 1) -> str:
    if pd.isna(value):
        return "Not defined"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _active_flags(row: pd.Series) -> list[str]:
    return [column.removeprefix("flag_").replace("_", " ") for column in row.index if column.startswith("flag_") and bool(row[column])]


def generate_patient_reports(
    measurements: pd.DataFrame,
    classified_metrics: pd.DataFrame,
    output_dir: str | Path,
) -> list[Path]:
    """Write one ground-truth-free report per patient."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    metadata_columns = [
        "age_years",
        "sex",
        "bmi_kg_m2",
        "meal_carbohydrates_g",
        "exercise_minutes_24h",
        "sleep_hours",
    ]
    for _, metric in classified_metrics.sort_values("patient_id").iterrows():
        patient_id = metric["patient_id"]
        patient = measurements[measurements["patient_id"] == patient_id].sort_values("time_min")
        metadata = patient.iloc[0]
        flags = _active_flags(metric)
        measurement_rows = "\n".join(
            f"| {int(row.time_min)} | {row.glucose_mg_dl:.1f} |"
            for row in patient.itertuples()
        )
        metadata_rows = "\n".join(
            f"- {column.replace('_', ' ').title()}: {_format(metadata[column])}"
            for column in metadata_columns
        )
        content = f"""# Patient report: {patient_id}

## Metadata

{metadata_rows}

## Measurements

| Time after meal (min) | Glucose (mg/dL) |
|---:|---:|
{measurement_rows}

![Glucose curve](../../figures/patients/{patient_id}.png)

## Analysis

- Educational response category: **{metric['predicted_group']}**
- Fasting glucose: {_format(metric['fasting_glucose'])} mg/dL
- Peak glucose: {_format(metric['peak_glucose'])} mg/dL at {int(metric['time_to_peak_min'])} minutes
- Glucose increase: {_format(metric['glucose_increase'])} mg/dL
- Absolute recovery: {_format(metric['absolute_recovery'])} mg/dL
- Recovery: {_format(metric['recovery_percent'])}%
- Average glucose: {_format(metric['average_glucose'])} mg/dL
- Glucose variability: {_format(metric['glucose_variability'])} mg/dL
- Total AUC: {_format(metric['auc_total_mg_dl_min'], 0)} mg/dL·min
- Incremental AUC: {_format(metric['auc_incremental_mg_dl_min'], 0)} mg/dL·min
- Requires review: {'Yes' if metric['requires_review'] else 'No'}
- Review flags: {', '.join(flags) if flags else 'None'}

## Important limitation

{DISCLAIMER}
"""
        path = output / f"{patient_id}.md"
        path.write_text(content, encoding="utf-8")
        paths.append(path)
    return paths


def generate_overall_report(
    measurements: pd.DataFrame,
    classified_metrics: pd.DataFrame,
    confusion: pd.DataFrame,
    scores: dict[str, float],
    class_scores: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Write the cohort summary and educational classifier evaluation."""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    truth = measurements[["patient_id", "ground_truth_group"]].drop_duplicates("patient_id")
    highest = measurements.loc[measurements["glucose_mg_dl"].idxmax()]
    lowest = measurements.loc[measurements["glucose_mg_dl"].idxmin()]
    true_counts = truth["ground_truth_group"].value_counts()
    predicted_counts = classified_metrics["predicted_group"].value_counts()
    count_rows = "\n".join(
        f"| {group} | {int(true_counts.get(group, 0))} | {int(predicted_counts.get(group, 0))} |"
        for group in GROUPS
    )
    confusion_rows = "\n".join(
        f"| {group} | " + " | ".join(str(int(confusion.loc[group, predicted])) for predicted in GROUPS) + " |"
        for group in GROUPS
    )
    score_rows = "\n".join(
        f"| {row.group} | {row.precision:.1%} | {row.recall:.1%} |"
        for row in class_scores.itertuples()
    )
    content = f"""# Overall synthetic cohort report

## Summary

- Patients: {classified_metrics['patient_id'].nunique()}
- Measurements: {len(measurements)}
- Mean fasting glucose: {classified_metrics['fasting_glucose'].mean():.1f} mg/dL
- Mean peak glucose: {classified_metrics['peak_glucose'].mean():.1f} mg/dL
- Highest glucose: {highest['glucose_mg_dl']:.1f} mg/dL ({highest['patient_id']}, {int(highest['time_min'])} min)
- Lowest glucose: {lowest['glucose_mg_dl']:.1f} mg/dL ({lowest['patient_id']}, {int(lowest['time_min'])} min)
- Patients requiring review: {int(classified_metrics['requires_review'].sum())}

## Group counts

| Group | Simulated truth | Predicted |
|---|---:|---:|
{count_rows}

## Classifier evaluation

- Overall accuracy: {scores['accuracy']:.1%}
- Balanced accuracy: {scores['balanced_accuracy']:.1%}

| Actual \\ Predicted | {' | '.join(GROUPS)} |
|---|---:|---:|---:|
{confusion_rows}

| Group | Precision | Recall |
|---|---:|---:|
{score_rows}

## Visualizations

- [All patient curves](../figures/all_patient_curves.png)
- [Group mean curves](../figures/group_mean_curves.png)
- [Fasting histogram](../figures/fasting_histogram.png)
- [Metric boxplots](../figures/group_boxplots.png)
- [Confusion matrix](../figures/confusion_matrix.png)
- [Exploratory scatterplots](../figures/scatterplots.png)

## Interpretation and limitations

The cohort is synthetic and enriched for higher-risk clinic attendees. Associations with age, BMI, sleep, or exercise are descriptive and do not establish causation. Group labels were generated from overlapping response profiles, while predictions use only fasting and 120-minute glucose.

The educational thresholds are contextualized by the [NIDDK overview of diabetes tests and diagnosis](https://www.niddk.nih.gov/health-information/diabetes/overview/tests-diagnosis). The higher-risk cohort design is informed by, but deliberately enriched relative to, [RKI Diabetes Surveillance](https://diabsurv.rki.de/Webs/Diabsurv/EN/diabetes-in-germany/adults/adults-node.html).

{DISCLAIMER}
"""
    output.write_text(content, encoding="utf-8")
    return output
