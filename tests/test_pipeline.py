from __future__ import annotations

from pathlib import Path

import pandas as pd

from blood_sugar_analysis.cli import main


def test_run_all_creates_complete_artifact_set(tmp_path: Path) -> None:
    raw_path = tmp_path / "raw.csv"
    output_dir = tmp_path / "analysis"

    result = main(
        [
            "run-all",
            "--raw-output",
            str(raw_path),
            "--output-dir",
            str(output_dir),
        ]
    )

    assert result == 0
    assert raw_path.is_file()
    assert (output_dir / "cleaned_measurements.csv").is_file()
    assert (output_dir / "patient_metrics.csv").is_file()
    assert (output_dir / "reports" / "overall_report.md").is_file()
    assert len(list((output_dir / "reports" / "patients").glob("P*.md"))) == 45
    assert len(list((output_dir / "figures" / "patients").glob("P*.png"))) == 45
    assert len(list((output_dir / "figures").glob("*.png"))) == 6

    metrics = pd.read_csv(output_dir / "patient_metrics.csv")
    assert "ground_truth_group" not in metrics.columns
    report = (output_dir / "reports" / "overall_report.md").read_text(encoding="utf-8")
    assert "not medical diagnoses" in report
    patient_report = (output_dir / "reports" / "patients" / "P001.md").read_text(
        encoding="utf-8"
    )
    assert "ground_truth" not in patient_report
    assert "Simulated truth" not in patient_report
