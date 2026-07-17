from __future__ import annotations

import pytest

from cellworld.data.synthetic import (
    SyntheticSplitConfig,
    SyntheticWorldConfig,
    build_synthetic_splits,
)
from cellworld.data.types import summarize_conditions


def test_synthetic_world_has_heldout_combos() -> None:
    splits, ground_truth = build_synthetic_splits(
        SyntheticWorldConfig(
            genes=16, programs=4, cell_types=2, perturbation_genes=7, cells_per_condition=12
        ),
        SyntheticSplitConfig(train_conditions=24, val_conditions=4, test_conditions=7),
        seed=11,
    )

    train_genes = {condition.genes for condition in splits["train"]}
    test_genes = {condition.genes for condition in splits["test"]}

    assert splits["train"][0].source.shape == (12, 16)
    assert ground_truth.adjacency.shape == (16, 16)
    assert train_genes.isdisjoint(test_genes)
    assert all(len(genes) > 1 for genes in test_genes)
    assert {genes for genes in train_genes if len(genes) == 1}

    summary = summarize_conditions(splits["test"])
    assert summary["unique_interventions"] == len(test_genes)
    assert len(summary["interventions"]) == len(test_genes)


def test_unseen_gene_protocol_excludes_test_genes_from_training() -> None:
    splits, _ = build_synthetic_splits(
        SyntheticWorldConfig(
            genes=16, programs=4, cell_types=2, perturbation_genes=7, cells_per_condition=12
        ),
        SyntheticSplitConfig(
            train_conditions=24,
            val_conditions=4,
            test_conditions=12,
            protocol="unseen_genes",
            heldout_gene_fraction=0.3,
        ),
        seed=19,
    )

    train_genes = {gene for condition in splits["train"] for gene in condition.genes}
    assert all(
        any(gene not in train_genes for gene in condition.genes) for condition in splits["test"]
    )


def test_unknown_split_protocol_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown synthetic split protocol"):
        build_synthetic_splits(
            SyntheticWorldConfig(
                genes=12,
                programs=3,
                cell_types=2,
                perturbation_genes=5,
                cells_per_condition=8,
            ),
            SyntheticSplitConfig(
                train_conditions=8,
                val_conditions=2,
                test_conditions=2,
                protocol="leaky",
            ),
            seed=3,
        )
