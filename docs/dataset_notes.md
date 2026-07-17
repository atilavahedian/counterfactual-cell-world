# Dataset Notes

The first benchmark in this repo is synthetic on purpose. For counterfactual perturbation modeling, a synthetic world gives us something real single-cell datasets usually do not give us: known regulatory edges, known intervention targets, and auditable OOD splits.

The repo does not treat all held-out interventions as equivalent. The `heldout_combinations` protocol tests compositional generalization over genes seen individually during training. The `unseen_genes` protocol tests zero-shot transfer to perturbation targets excluded from training. Both record the exact intervention sets in the run manifest.

The path toward real data is separate:

- Use public Perturb-seq or CRISPR screen datasets when the task is perturbation response.
- Use CELLxGENE metadata to discover single-cell atlases, but do not mix atlas data into perturbation training unless the experimental design is compatible.
- Treat batch, donor, tissue, assay, and cell-type labels as possible confounders, not harmless metadata.

Live checks made while setting up this repo:

- CELLxGENE Discover returned 377 public collections from its curation API on May 24, 2026.
- PubMed returned current 2026 single-cell perturbation and generative-cell-model papers, including work on multi-omics perturbation prediction and large single-cell foundation models.

The next serious step is not a bigger model. It is a real-data benchmark with frozen gene, combination, cell-type, donor, and batch boundaries; established perturbation-prediction baselines; and metrics that check distribution shape and differential response rather than only mean expression.
