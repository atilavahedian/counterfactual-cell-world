from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    from cellworld.training import run_synthetic_suite
    from cellworld.utils.config import load_yaml

    parser = argparse.ArgumentParser(
        description="Run one synthetic counterfactual benchmark across multiple seeds."
    )
    parser.add_argument("--config", default="configs/synthetic_small.yaml")
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17, 29, 43, 71])
    parser.add_argument("--output-root", default="runs")
    args = parser.parse_args()

    suite_dir = run_synthetic_suite(
        load_yaml(args.config),
        seeds=args.seeds,
        output_root=args.output_root,
    )
    print(f"wrote suite artifacts to {suite_dir}")


if __name__ == "__main__":
    main()
