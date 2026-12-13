"""Simulate RNA-seq counts with known differentially expressed genes."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Dataset:
    counts: pd.DataFrame
    groups: dict[str, str]
    truly_de: set[str]
    true_lfc: pd.Series


def simulate_counts(n_genes: int = 6000, n_per_group: int = 6,
                    de_fraction: float = 0.08, lfc_scale: float = 1.2,
                    dispersion: float = 0.15, depth: int = 12_000_000,
                    dominant_genes: int = 0, dominant_share: float = 0.0,
                    seed: int = 0) -> Dataset:
    """Negative-binomial counts for two groups.

    dominant_genes and dominant_share create the situation that breaks
    total-count normalisation: a few genes taking a large share of the library in
    one group only. Setting dominant_share above zero is how the normalisation
    comparison in the figures is made.
    """
    rng = np.random.default_rng(seed)

    base = rng.lognormal(mean=4.0, sigma=1.6, size=n_genes)
    base = np.clip(base, 1.0, None)

    n_de = int(n_genes * de_fraction)
    de_idx = rng.choice(n_genes, size=n_de, replace=False)
    true_lfc = np.zeros(n_genes)
    true_lfc[de_idx] = rng.normal(0.0, lfc_scale, size=n_de)
    # Keep the effects meaningful: tiny ones are not what the benchmark is about.
    small = np.abs(true_lfc) < 0.5
    true_lfc[small & (true_lfc != 0)] = 0.0
    de_idx = np.flatnonzero(true_lfc != 0)

    genes = [f"gene{i:05d}" for i in range(n_genes)]
    samples, labels = [], {}
    columns = {}

    for group, sign in (("control", 0.0), ("treated", 1.0)):
        for r in range(n_per_group):
            name = f"{group}_{r + 1}"
            samples.append(name)
            labels[name] = group
            mu = base * (2.0 ** (true_lfc * sign))
            if dominant_genes and sign == 1.0:
                # A few genes soak up a large share of the library in one group.
                mu = mu.copy()
                mu[:dominant_genes] *= 1.0
                extra = dominant_share * mu.sum() / max(dominant_genes, 1)
                mu[:dominant_genes] += extra
            mu = mu / mu.sum() * depth
            size = 1.0 / dispersion
            p = size / (size + mu)
            columns[name] = rng.negative_binomial(size, p)

    counts = pd.DataFrame(columns, index=genes)
    return Dataset(counts=counts, groups=labels,
                   truly_de={genes[i] for i in de_idx},
                   true_lfc=pd.Series(true_lfc, index=genes))
