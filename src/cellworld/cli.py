from __future__ import annotations

import argparse

from cellworld.training import train_synthetic
from cellworld.training.suite import run_synthetic_suite
from cellworld.utils.config import load_yaml


def train_main() -> None:
    parser = argparse.ArgumentParser(description="Train Counterfactual Cell World.")
    parser.add_argument("--config", required=True, help="Path to a YAML config.")
    parser.add_argument("--output-root", default="runs", help="Directory for run artifacts.")
    args = parser.parse_args()

    run_dir = train_synthetic(load_yaml(args.config), output_root=args.output_root)
    print(f"wrote run artifacts to {run_dir}")


def suite_main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Counterfactual Cell World across independent synthetic worlds."
    )
    parser.add_argument("--config", required=True, help="Path to a YAML config.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17, 29, 43, 71])
    parser.add_argument("--output-root", default="runs", help="Directory for run artifacts.")
    args = parser.parse_args()

    suite_dir = run_synthetic_suite(
        load_yaml(args.config),
        seeds=args.seeds,
        output_root=args.output_root,
    )
    print(f"wrote suite artifacts to {suite_dir}")
