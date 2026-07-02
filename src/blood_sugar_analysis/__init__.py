"""Synthetic blood sugar analysis package.

This project is educational software, not a medical device.
"""

from .analysis import calculate_patient_metrics, classify_responses
from .generator import DEFAULT_GROUP_COUNTS, generate_dataset
from .validation import DataValidationError, validate_and_clean

__all__ = [
    "DEFAULT_GROUP_COUNTS",
    "DataValidationError",
    "calculate_patient_metrics",
    "classify_responses",
    "generate_dataset",
    "validate_and_clean",
]

