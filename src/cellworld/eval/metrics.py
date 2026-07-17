from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Dict

import numpy as np
import torch

from cellworld.models.world import mmd_rbf


METRIC_NAMES = (
    "mse",
    "mae",
    "mmd",
    "energy_distance",
    "mean_gene_correlation",
    "coverage_90",
    "delta_mean_rmse",
    "delta_mean_correlation",
    "effect_direction_accuracy",
)


def evaluate_population_predictions(
    prediction: torch.Tensor,
    target: torch.Tensor,
    logvar: torch.Tensor,
    source: torch.Tensor | None = None,
) -> Dict[str, float]:
    prediction = _as_batched_population(prediction)
    target = _as_batched_population(target)
    logvar = _as_batched_population(logvar)
    if source is not None:
        source = _as_batched_population(source)

    with torch.no_grad():
        mse = torch.mean((prediction - target).pow(2)).item()
        mae = torch.mean(torch.abs(prediction - target)).item()
        mmd = mmd_rbf(prediction, target).item()
        energy = _energy_distance(prediction, target).item()
        correlation = _mean_gene_correlation(prediction, target)
        coverage = _gaussian_coverage(prediction, logvar, target, z_value=1.64)
    metrics = {
        "mse": mse,
        "mae": mae,
        "mmd": mmd,
        "energy_distance": energy,
        "mean_gene_correlation": correlation,
        "coverage_90": coverage,
    }
    if source is not None:
        metrics.update(_effect_metrics(prediction, target, source))
    return metrics


def summarize_metric_rows(
    rows: Sequence[Mapping[str, object]],
    *,
    bootstrap_samples: int = 2_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Dict[str, Dict[str, float | int]]:
    """Summarize condition-level metrics with deterministic bootstrap intervals."""

    if not rows:
        return {}
    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between zero and one")

    rng = np.random.default_rng(seed)
    alpha = (1.0 - confidence) / 2.0
    summaries: Dict[str, Dict[str, float | int]] = {}
    for metric in METRIC_NAMES:
        values = np.asarray(
            [float(row[metric]) for row in rows if metric in row],
            dtype=np.float64,
        )
        if values.size == 0:
            continue
        indices = rng.integers(0, values.size, size=(bootstrap_samples, values.size))
        bootstrap_means = values[indices].mean(axis=1)
        summaries[metric] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
            "ci_low": float(np.quantile(bootstrap_means, alpha)),
            "ci_high": float(np.quantile(bootstrap_means, 1.0 - alpha)),
            "n": int(values.size),
        }
    return summaries


def stratify_metric_rows(
    rows: Sequence[Mapping[str, object]],
    key: str,
    *,
    bootstrap_samples: int = 2_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Dict[str, Dict[str, Dict[str, float | int]]]:
    """Return the same uncertainty report for each value of a metadata field."""

    groups: Dict[str, list[Mapping[str, object]]] = {}
    for row in rows:
        if key not in row:
            raise KeyError(f"Missing stratification key: {key}")
        groups.setdefault(str(row[key]), []).append(row)
    return {
        value: summarize_metric_rows(
            group,
            bootstrap_samples=bootstrap_samples,
            confidence=confidence,
            seed=seed + index,
        )
        for index, (value, group) in enumerate(sorted(groups.items()))
    }


def metric_means(
    summary: Mapping[str, Mapping[str, float | int]],
) -> Dict[str, float]:
    """Extract the legacy flat metric mapping from an uncertainty report."""

    return {metric: float(values["mean"]) for metric, values in summary.items()}


def _as_batched_population(value: torch.Tensor) -> torch.Tensor:
    if value.ndim == 2:
        return value.unsqueeze(0)
    if value.ndim != 3:
        raise ValueError(
            "Population tensors must have shape [cells, genes] or [batch, cells, genes]."
        )
    return value


def _effect_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    source: torch.Tensor,
) -> Dict[str, float]:
    predicted_delta = prediction.mean(dim=1) - source.mean(dim=1)
    target_delta = target.mean(dim=1) - source.mean(dim=1)
    delta_rmse = torch.sqrt(torch.mean((predicted_delta - target_delta).pow(2))).item()

    predicted_flat = predicted_delta.detach().cpu().numpy().reshape(-1)
    target_flat = target_delta.detach().cpu().numpy().reshape(-1)
    if np.std(predicted_flat) < 1e-8 or np.std(target_flat) < 1e-8:
        delta_correlation = 0.0
    else:
        delta_correlation = float(np.corrcoef(predicted_flat, target_flat)[0, 1])

    active = torch.abs(target_delta) >= 0.02
    if torch.any(active):
        direction = (
            (torch.sign(predicted_delta[active]) == torch.sign(target_delta[active]))
            .float()
            .mean()
            .item()
        )
    else:
        direction = 1.0
    return {
        "delta_mean_rmse": delta_rmse,
        "delta_mean_correlation": delta_correlation,
        "effect_direction_accuracy": direction,
    }


def _energy_distance(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    cross = torch.cdist(prediction, target).mean(dim=(1, 2))
    pred = torch.cdist(prediction, prediction).mean(dim=(1, 2))
    tgt = torch.cdist(target, target).mean(dim=(1, 2))
    return (2.0 * cross - pred - tgt).mean()


def _mean_gene_correlation(prediction: torch.Tensor, target: torch.Tensor) -> float:
    pred_np = prediction.detach().cpu().numpy().reshape(-1, prediction.shape[-1])
    target_np = target.detach().cpu().numpy().reshape(-1, target.shape[-1])
    values = []
    for gene in range(pred_np.shape[1]):
        left = pred_np[:, gene]
        right = target_np[:, gene]
        if np.std(left) < 1e-8 or np.std(right) < 1e-8:
            continue
        values.append(float(np.corrcoef(left, right)[0, 1]))
    return float(np.mean(values)) if values else 0.0


def _gaussian_coverage(
    mean: torch.Tensor,
    logvar: torch.Tensor,
    target: torch.Tensor,
    z_value: float,
) -> float:
    std = torch.exp(0.5 * logvar)
    lower = mean - z_value * std
    upper = mean + z_value * std
    return torch.logical_and(target >= lower, target <= upper).float().mean().item()
