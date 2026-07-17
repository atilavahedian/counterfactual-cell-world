from __future__ import annotations

import torch

from cellworld.eval import (
    evaluate_population_predictions,
    metric_means,
    stratify_metric_rows,
    summarize_metric_rows,
)


def test_metrics_reward_matching_population() -> None:
    target = torch.randn(2, 10, 6)
    close = target + 0.01 * torch.randn_like(target)
    far = target + 2.0
    logvar = torch.zeros_like(target)

    close_metrics = evaluate_population_predictions(close, target, logvar)
    far_metrics = evaluate_population_predictions(far, target, logvar)

    assert close_metrics["mse"] < far_metrics["mse"]
    assert close_metrics["mmd"] < far_metrics["mmd"]


def test_effect_metrics_measure_change_from_source() -> None:
    source = torch.zeros(2, 8, 4)
    target = source.clone()
    target[:, :, 0] = 1.0
    target[:, :, 1] = -0.5
    exact = target.clone()
    no_change = source.clone()
    logvar = torch.zeros_like(target)

    exact_metrics = evaluate_population_predictions(exact, target, logvar, source=source)
    no_change_metrics = evaluate_population_predictions(no_change, target, logvar, source=source)

    assert exact_metrics["delta_mean_rmse"] == 0.0
    assert exact_metrics["effect_direction_accuracy"] == 1.0
    assert exact_metrics["delta_mean_correlation"] > no_change_metrics["delta_mean_correlation"]


def test_condition_summaries_are_deterministic_and_stratified() -> None:
    rows = [
        {"combo_order": 1, "mse": 0.1, "mae": 0.2},
        {"combo_order": 1, "mse": 0.3, "mae": 0.4},
        {"combo_order": 2, "mse": 0.8, "mae": 0.9},
    ]

    first = summarize_metric_rows(rows, bootstrap_samples=200, seed=17)
    second = summarize_metric_rows(rows, bootstrap_samples=200, seed=17)
    strata = stratify_metric_rows(rows, "combo_order", bootstrap_samples=100, seed=17)

    assert first == second
    assert first["mse"]["ci_low"] <= first["mse"]["mean"] <= first["mse"]["ci_high"]
    assert metric_means(first)["mse"] == first["mse"]["mean"]
    assert strata["1"]["mse"]["n"] == 2
    assert strata["2"]["mse"]["n"] == 1
