# Reproducibility

The checked experiments use two frozen configs:

- `configs/synthetic_small.yaml`: held-out combinations of genes observed individually during training.
- `configs/synthetic_unseen_genes.yaml`: test interventions containing genes absent from training.

```bash
uv sync --extra dev
uv run python scripts/run_synthetic.py --config configs/synthetic_small.yaml
uv run python scripts/run_synthetic.py --config configs/synthetic_unseen_genes.yaml
uv run python scripts/run_synthetic_suite.py --config configs/synthetic_small.yaml --seeds 7 17 29 43 71
uv run python scripts/run_synthetic_suite.py --config configs/synthetic_unseen_genes.yaml --seeds 7 17 29 43 71
uv run python scripts/make_figures.py --run-dir runs/synthetic_small
uv run pytest
```

Single-seed condition-level reports live in `results/synthetic_small` and `results/synthetic_unseen_genes`. Aggregate reports live in the corresponding `*_suite` directories. Checkpoints, prediction tensors, and per-seed scratch directories are ignored; the compact evidence required to audit the claims is committed.

## OOD Protocols

Both protocols use:

- train: 72 conditions
- validation: 18 conditions
- test: 18 conditions
- genes: 32
- cells per condition: 64

`heldout_combinations` makes every test intervention a multi-gene combination not present in training. `unseen_genes` makes every test intervention contain at least one gene absent from every training intervention. The exact intervention sets are included in each run's `split_summary`.

## Five-Seed Checked Result

Means across seeds `7, 17, 29, 43, 71`:

| protocol | method | MSE | MAE | MMD | gene correlation | effect correlation |
|---|---|---:|---:|---:|---:|---:|
| held-out combinations | model | 0.0353 | 0.1378 | 0.0621 | 0.8546 | 0.7397 |
| held-out combinations | direct shift | 0.0897 | — | 0.1259 | 0.7811 | 0.3288 |
| unseen genes | model | 0.0337 | 0.1338 | 0.0575 | 0.8597 | 0.7194 |
| unseen genes | direct shift | 0.0869 | — | 0.1180 | 0.7859 | 0.3183 |

Each suite summary contains standard deviations and deterministic bootstrap intervals across seeds. Five worlds are enough to expose seed sensitivity but too few for strong inferential claims. These numbers are not claims about real cells; they show that the implementation learns reusable structure in the controlled generator under two explicitly different OOD regimes.
