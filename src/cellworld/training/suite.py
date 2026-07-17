from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, Sequence

import pandas as pd

from cellworld.eval import summarize_metric_rows
from cellworld.training.trainer import train_synthetic
from cellworld.utils.config import ensure_dir


def run_synthetic_suite(
    config: Dict[str, Any],
    seeds: Sequence[int],
    output_root: str = "runs",
) -> Path:
    """Run one frozen experiment config across independent synthetic worlds."""

    unique_seeds = list(dict.fromkeys(int(seed) for seed in seeds))
    if len(unique_seeds) < 2:
        raise ValueError("A research suite requires at least two distinct seeds.")

    base_name = str(config.get("output", {}).get("run_name", "synthetic"))
    suite_dir = ensure_dir(str(Path(output_root) / f"{base_name}_suite"))
    records = []
    for seed in unique_seeds:
        run_config = copy.deepcopy(config)
        run_config["seed"] = seed
        run_config.setdefault("output", {})["run_name"] = f"{base_name}_seed_{seed}"
        run_dir = train_synthetic(run_config, output_root=output_root)
        with (run_dir / "metrics.json").open("r", encoding="utf-8") as handle:
            report = json.load(handle)
        records.append(
            {
                "seed": seed,
                "run_dir": str(run_dir),
                "test_metrics": report["test_metrics"],
                "baseline_metrics": report["baseline_metrics"],
            }
        )

    evaluation = config.get("evaluation", {})
    summary = summarize_suite_records(
        records,
        bootstrap_samples=int(evaluation.get("bootstrap_samples", 2_000)),
        confidence=float(evaluation.get("confidence", 0.95)),
        seed=int(evaluation.get("seed", 1_729)),
    )
    summary.update(
        {
            "config": config,
            "seeds": unique_seeds,
            "runs": [{"seed": record["seed"], "run_dir": record["run_dir"]} for record in records],
        }
    )

    with (suite_dir / "suite_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    pd.DataFrame(_flatten_suite_records(records)).to_csv(
        suite_dir / "suite_runs.csv",
        index=False,
    )
    return suite_dir


def summarize_suite_records(
    records: Sequence[Dict[str, Any]],
    *,
    bootstrap_samples: int = 2_000,
    confidence: float = 0.95,
    seed: int = 1_729,
) -> Dict[str, Any]:
    if not records:
        raise ValueError("Cannot summarize an empty experiment suite.")

    model_rows = [record["test_metrics"] for record in records]
    baseline_names = sorted(
        set.intersection(*(set(record["baseline_metrics"]) for record in records))
    )
    return {
        "model": summarize_metric_rows(
            model_rows,
            bootstrap_samples=bootstrap_samples,
            confidence=confidence,
            seed=seed,
        ),
        "baselines": {
            name: summarize_metric_rows(
                [record["baseline_metrics"][name] for record in records],
                bootstrap_samples=bootstrap_samples,
                confidence=confidence,
                seed=seed + index + 1,
            )
            for index, name in enumerate(baseline_names)
        },
    }


def _flatten_suite_records(records: Sequence[Dict[str, Any]]) -> list[Dict[str, object]]:
    rows: list[Dict[str, object]] = []
    for record in records:
        rows.append(
            {
                "seed": record["seed"],
                "method": "model",
                "run_dir": record["run_dir"],
                **record["test_metrics"],
            }
        )
        for method, metrics in sorted(record["baseline_metrics"].items()):
            rows.append(
                {
                    "seed": record["seed"],
                    "method": method,
                    "run_dir": record["run_dir"],
                    **metrics,
                }
            )
    return rows
