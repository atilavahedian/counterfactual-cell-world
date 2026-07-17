# Counterfactual Cell World

Counterfactual Cell World is a research implementation for predicting how a cell population changes after a perturbation that was not seen during training. The first benchmark is synthetic by design: it gives us ground truth gene programs, known interventions, and enough control to check whether the model learned counterfactual structure or only memorized labels.

The project is organized as a small lab repo:

- a controllable single-cell perturbation simulator
- a PyTorch model for distribution-level counterfactual prediction
- training and evaluation scripts
- figures and a short technical note
- tests for the math and data contracts

This is not meant to look finished by hiding the hard parts. The point is to make the assumptions visible, make the failure modes measurable, and keep the code clean enough to extend toward real Perturb-seq data.

## Quick Start

```bash
uv sync
uv run python scripts/run_synthetic.py --config configs/synthetic_small.yaml
uv run python scripts/run_synthetic_suite.py --config configs/synthetic_small.yaml
uv run python scripts/make_figures.py --run-dir runs/synthetic_small
uv run pytest
```

The short paper-style note is in [`paper/main.pdf`](paper/main.pdf). The source is in [`paper/main.tex`](paper/main.tex).

## What The Model Tries To Learn

Given a source cell state distribution, a perturbation, a dose, and a time point, the model predicts the target post-intervention distribution. It does this with three parts:

1. a learned sparse gene interaction map
2. a continuous latent transition model conditioned on interventions
3. a probabilistic decoder trained with likelihood and distribution matching losses

The synthetic benchmark exposes two distinct OOD protocols:

- `heldout_combinations`: every test intervention is an unseen multi-gene combination, while single-gene interventions remain available to training.
- `unseen_genes`: every test intervention contains a gene that is absent from all training interventions.

Keeping these protocols separate prevents a result on familiar genes in a new combination from being presented as zero-shot generalization to new genes.

![Counterfactual population flow](docs/figures/repo_hero.png)

## Five-Seed Benchmark Snapshot

The checked suites use seeds `7, 17, 29, 43, 71`, with 18 test conditions per synthetic world. Values below are means across worlds; brackets are deterministic 95% bootstrap intervals across the five seeds. The intervals are descriptive with such a small sample and are not a substitute for real-data replication.

| OOD protocol | method | MSE | MMD | mean gene correlation | perturbation-effect correlation |
|---|---|---:|---:|---:|---:|
| held-out combinations | **model** | **0.0353** `[0.0268, 0.0420]` | **0.0621** | **0.8546** | **0.7397** |
| held-out combinations | direct shift | 0.0897 | 0.1259 | 0.7811 | 0.3288 |
| unseen genes | **model** | **0.0337** `[0.0262, 0.0382]` | **0.0575** | **0.8597** | **0.7194** |
| unseen genes | direct shift | 0.0869 | 0.1180 | 0.7859 | 0.3183 |

Every run also reports an identity/no-change baseline, mean-shift baseline, condition-level CSV, bootstrap intervals, and metrics stratified by combination order and cell type. Full machine-readable evidence lives in `results/synthetic_small_suite` and `results/synthetic_unseen_genes_suite`.

![Held-out metrics](docs/figures/heldout_metrics.png)

![Learned graph against simulator graph](docs/figures/graph_recovery.png)

## Current Status

The controlled result now survives five independent synthetic worlds and two non-equivalent OOD protocols. This is stronger evidence that the implementation learns reusable simulator structure, but it is still not evidence of biological validity. The next milestone is a frozen real Perturb-seq benchmark with established biological baselines and batch-aware evaluation.

## Repository Map

- `src/cellworld/data`: synthetic world, dataset contracts, CELLxGENE metadata helper
- `src/cellworld/models`: learned gene graph, latent transition, decoder, losses
- `src/cellworld/training`: training loop, checkpointing, baselines, artifact export
- `src/cellworld/eval`: distribution-level metrics
- `results/synthetic_small`: checked condition-level evidence for one reproducible seed
- `results/*_suite`: five-seed aggregate reports and per-run metric tables
- `docs/figures`: generated figures used by the README and note
- `paper`: compact technical writeup
