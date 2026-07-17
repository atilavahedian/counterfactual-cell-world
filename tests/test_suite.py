from __future__ import annotations

import pytest

from cellworld.training.suite import summarize_suite_records


def test_suite_summary_aggregates_models_and_common_baselines() -> None:
    records = [
        {
            "seed": 7,
            "run_dir": "runs/seed_7",
            "test_metrics": {"mse": 0.2, "mean_gene_correlation": 0.7},
            "baseline_metrics": {
                "identity": {"mse": 0.5, "mean_gene_correlation": 0.4},
            },
        },
        {
            "seed": 17,
            "run_dir": "runs/seed_17",
            "test_metrics": {"mse": 0.4, "mean_gene_correlation": 0.5},
            "baseline_metrics": {
                "identity": {"mse": 0.7, "mean_gene_correlation": 0.3},
            },
        },
    ]

    summary = summarize_suite_records(records, bootstrap_samples=100, seed=3)

    assert summary["model"]["mse"]["mean"] == pytest.approx(0.3)
    assert summary["model"]["mse"]["n"] == 2
    assert summary["baselines"]["identity"]["mse"]["mean"] == pytest.approx(0.6)


def test_suite_summary_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="empty experiment suite"):
        summarize_suite_records([])
