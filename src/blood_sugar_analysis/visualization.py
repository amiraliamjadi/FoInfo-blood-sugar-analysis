"""Static visualizations for patient and cohort glucose responses."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .schema import GROUPS, MEASUREMENT_TIMES

GROUP_PALETTE = {
    "Healthy": "#2a9d8f",
    "Prediabetes-like": "#e9c46a",
    "Diabetes-like": "#e76f51",
}


def _finish(figure: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def _base_axes(title: str, ylabel: str = "Glucose (mg/dL)") -> tuple[plt.Figure, plt.Axes]:
    figure, axes = plt.subplots(figsize=(8, 5))
    axes.set_title(title)
    axes.set_xlabel("Time after meal (minutes)")
    axes.set_ylabel(ylabel)
    axes.set_xticks(MEASUREMENT_TIMES)
    axes.grid(alpha=0.2)
    return figure, axes


def create_visualizations(
    measurements: pd.DataFrame,
    classified_metrics: pd.DataFrame,
    confusion: pd.DataFrame,
    output_dir: str | Path,
) -> list[Path]:
    """Create every required figure and return the paths written."""

    sns.set_theme(style="whitegrid", context="notebook")
    output = Path(output_dir)
    patient_dir = output / "patients"
    paths: list[Path] = []

    for patient_id, patient in measurements.groupby("patient_id", sort=True):
        figure, axes = _base_axes(f"Glucose response: {patient_id}")
        axes.plot(patient["time_min"], patient["glucose_mg_dl"], marker="o", linewidth=2)
        path = patient_dir / f"{patient_id}.png"
        _finish(figure, path)
        paths.append(path)

    figure, axes = _base_axes("All patient glucose responses")
    for (_, group), patient in measurements.groupby(
        ["patient_id", "ground_truth_group"], sort=False
    ):
        axes.plot(
            patient["time_min"],
            patient["glucose_mg_dl"],
            color=GROUP_PALETTE[group],
            alpha=0.28,
            linewidth=1.2,
        )
    for group in GROUPS:
        axes.plot([], [], color=GROUP_PALETTE[group], label=group)
    axes.legend(title="Simulated group")
    path = output / "all_patient_curves.png"
    _finish(figure, path)
    paths.append(path)

    figure, axes = _base_axes("Mean glucose response by simulated group")
    summary = (
        measurements.groupby(["ground_truth_group", "time_min"], observed=True)[
            "glucose_mg_dl"
        ]
        .agg(["mean", "std"])
        .reset_index()
    )
    for group in GROUPS:
        group_data = summary[summary["ground_truth_group"] == group]
        x = group_data["time_min"].to_numpy()
        mean = group_data["mean"].to_numpy()
        std = group_data["std"].fillna(0).to_numpy()
        axes.plot(x, mean, marker="o", label=group, color=GROUP_PALETTE[group])
        axes.fill_between(x, mean - std, mean + std, color=GROUP_PALETTE[group], alpha=0.16)
    axes.legend(title="Simulated group")
    path = output / "group_mean_curves.png"
    _finish(figure, path)
    paths.append(path)

    metadata = measurements.drop_duplicates("patient_id").drop(columns=["time_min", "glucose_mg_dl"])
    plot_data = classified_metrics.merge(metadata, on="patient_id", validate="one_to_one")

    figure, axes = plt.subplots(figsize=(8, 5))
    sns.histplot(
        data=plot_data,
        x="fasting_glucose",
        hue="ground_truth_group",
        hue_order=GROUPS,
        palette=GROUP_PALETTE,
        bins=12,
        multiple="layer",
        alpha=0.45,
        ax=axes,
    )
    axes.set(title="Distribution of fasting glucose", xlabel="Fasting glucose (mg/dL)")
    path = output / "fasting_histogram.png"
    _finish(figure, path)
    paths.append(path)

    box_metrics = {
        "fasting_glucose": "Fasting",
        "peak_glucose": "Peak",
        "glucose_120min": "120 min",
        "recovery_percent": "Recovery %",
        "auc_total_mg_dl_min": "Total AUC",
    }
    figure, axes = plt.subplots(2, 3, figsize=(15, 9))
    for axis, (column, title) in zip(axes.flat, box_metrics.items(), strict=False):
        grouped_values = [
            plot_data.loc[plot_data["ground_truth_group"] == group, column].dropna()
            for group in GROUPS
        ]
        artists = axis.boxplot(
            grouped_values,
            tick_labels=GROUPS,
            patch_artist=True,
            medianprops={"color": "#333333"},
        )
        for box, group in zip(artists["boxes"], GROUPS, strict=True):
            box.set_facecolor(GROUP_PALETTE[group])
            box.set_alpha(0.75)
        axis.set(title=title, xlabel="")
        axis.tick_params(axis="x", rotation=20)
    axes.flat[-1].axis("off")
    figure.suptitle("Patient metrics by simulated group", y=1.01)
    path = output / "group_boxplots.png"
    _finish(figure, path)
    paths.append(path)

    figure, axes = plt.subplots(figsize=(7, 5))
    sns.heatmap(confusion, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes)
    axes.set_title("Educational classifier confusion matrix")
    path = output / "confusion_matrix.png"
    _finish(figure, path)
    paths.append(path)

    comparisons = (
        ("age_years", "peak_glucose", "Age vs peak glucose", "Age (years)", "Peak glucose (mg/dL)"),
        ("bmi_kg_m2", "fasting_glucose", "BMI vs fasting glucose", "BMI (kg/m²)", "Fasting glucose (mg/dL)"),
        ("bmi_kg_m2", "peak_glucose", "BMI vs peak glucose", "BMI (kg/m²)", "Peak glucose (mg/dL)"),
        ("sleep_hours", "recovery_percent", "Sleep vs recovery", "Sleep (hours)", "Recovery (%)"),
        ("exercise_minutes_24h", "peak_glucose", "Exercise vs peak glucose", "Exercise in previous 24 h (min)", "Peak glucose (mg/dL)"),
    )
    figure, axes = plt.subplots(2, 3, figsize=(16, 9))
    for axis, (x, y, title, xlabel, ylabel) in zip(axes.flat, comparisons, strict=False):
        sns.scatterplot(
            data=plot_data,
            x=x,
            y=y,
            hue="ground_truth_group",
            hue_order=GROUPS,
            palette=GROUP_PALETTE,
            ax=axis,
            legend=False,
        )
        valid = plot_data[[x, y]].dropna()
        if len(valid) >= 2 and valid[x].nunique() > 1:
            coefficients = np.polyfit(valid[x], valid[y], 1)
            x_line = np.linspace(valid[x].min(), valid[x].max(), 100)
            axis.plot(x_line, coefficients[0] * x_line + coefficients[1], color="#555555")
        axis.set_title(title)
        axis.set_xlabel(xlabel)
        axis.set_ylabel(ylabel)
    axes.flat[-1].axis("off")
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=GROUP_PALETTE[group], label=group)
        for group in GROUPS
    ]
    figure.legend(handles=handles, loc="lower right", title="Simulated group")
    figure.suptitle("Exploratory associations (descriptive, not causal)", y=1.01)
    path = output / "scatterplots.png"
    _finish(figure, path)
    paths.append(path)
    return paths
