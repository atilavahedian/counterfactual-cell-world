"""Training entrypoints."""

from cellworld.training.trainer import EvaluationConfig, TrainingConfig, train_synthetic
from cellworld.training.suite import run_synthetic_suite, summarize_suite_records

__all__ = [
    "EvaluationConfig",
    "TrainingConfig",
    "run_synthetic_suite",
    "summarize_suite_records",
    "train_synthetic",
]
