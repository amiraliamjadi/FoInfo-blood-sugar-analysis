"""Command-line interface for the blood sugar analysis pipeline."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from .generator import DEFAULT_GROUP_COUNTS
from .pipeline import analyze_dataset, run_all, write_generated_dataset

DEFAULT_RAW_PATH = Path("data/raw/synthetic_measurements.csv")
DEFAULT_OUTPUT_DIR = Path("outputs")


def _add_generation_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--healthy", type=int, default=DEFAULT_GROUP_COUNTS["Healthy"])
    parser.add_argument(
        "--prediabetes", type=int, default=DEFAULT_GROUP_COUNTS["Prediabetes-like"]
    )
    parser.add_argument("--diabetes", type=int, default=DEFAULT_GROUP_COUNTS["Diabetes-like"])


def _counts(arguments: argparse.Namespace) -> dict[str, int]:
    return {
        "Healthy": arguments.healthy,
        "Prediabetes-like": arguments.prediabetes,
        "Diabetes-like": arguments.diabetes,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="blood-sugar",
        description="Analyze synthetic standardized-meal glucose responses (educational only).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate", help="Generate a synthetic raw CSV")
    generate.add_argument("--output", type=Path, default=DEFAULT_RAW_PATH)
    _add_generation_options(generate)

    analyze = subparsers.add_parser("analyze", help="Analyze an existing CSV")
    analyze.add_argument("--input", type=Path, default=DEFAULT_RAW_PATH)
    analyze.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)

    complete = subparsers.add_parser("run-all", help="Generate and analyze in one command")
    complete.add_argument("--raw-output", type=Path, default=DEFAULT_RAW_PATH)
    complete.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    _add_generation_options(complete)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    if arguments.command == "generate":
        path = write_generated_dataset(arguments.output, _counts(arguments), arguments.seed)
        print(f"Generated measurements: {path}")
        return 0
    if arguments.command == "analyze":
        artifacts = analyze_dataset(arguments.input, arguments.output_dir)
    else:
        artifacts = run_all(
            arguments.raw_output,
            arguments.output_dir,
            _counts(arguments),
            arguments.seed,
        )
    print("Analysis complete:")
    for label, path in artifacts.items():
        print(f"  {label}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

