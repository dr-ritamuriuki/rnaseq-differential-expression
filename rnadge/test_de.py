"""Differential expression testing and multiple-testing correction.

The test itself is a Welch t-test on log-transformed normalised counts. That is
deliberately a simpler model than a negative binomial GLM, and the limitations
section says so plainly. What this module is careful about is the part that is
most often got wrong in practice: what the correction is applied across, and
what an effect size means when a group mean is near zero.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class DEResult:
    """Per-gene results plus the decisions that produced them."""

    table: pd.DataFrame
    n_tested: int
    n_filtered_out: int
    alpha: float
    correction: str
    lfc_threshold: float

    @property
    def significant(self) -> pd.DataFrame:
        sig = self.table[
            (self.table["padj"] < self.alpha)
            & (self.table["log2fc"].abs() >= self.lfc_threshold)
        ]
        return sig.sort_values("padj")

    def summary(self) -> dict[str, object]:
        sig = self.significant
        return {
            "genes_tested": self.n_tested,
            "genes_filtered_before_testing": self.n_filtered_out,
            "alpha": self.alpha,
            "correction": self.correction,
            "lfc_threshold": self.lfc_threshold,
            "significant": len(sig),
            "significant_up": int((sig["log2fc"] > 0).sum()),
            "significant_down": int((sig["log2fc"] < 0).sum()),
        }


def benjamini_hochberg(pvalues: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values, monotonicity enforced."""
    p = np.asarray(pvalues, dtype=float)
    if np.any((p < 0) | (p > 1)):
        raise ValueError("p-values must lie in [0, 1]")
    n = p.size
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    # Adjusted p-values must not decrease as raw p-values increase.
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(ranked)
    out[order] = np.clip(ranked, 0, 1)
    return out


def log2_fold_change(group_a: np.ndarray, group_b: np.ndarray,
                     prior: float = 1.0) -> np.ndarray:
    """log2 of mean(b) over mean(a), with a prior count on both sides.

    The prior is not cosmetic. Without it a gene with a zero mean in one group
    gives an infinite fold change, which then dominates any ranking by effect
    size. With it, the fold change of a near-silent gene is bounded by how much
    evidence there actually is.
    """
    a = np.asarray(group_a, dtype=float).mean(axis=1) + prior
    b = np.asarray(group_b, dtype=float).mean(axis=1) + prior
    return np.log2(b / a)


def differential_expression(counts: pd.DataFrame, groups: dict[str, str],
                            reference: str, alpha: float = 0.05,
                            lfc_threshold: float = 0.0,
                            prior: float = 1.0,
                            n_filtered_out: int = 0) -> DEResult:
    """Test every gene for a difference between two groups.

    counts must already be normalised. groups maps sample name to group label.
    """
    missing = set(counts.columns) - set(groups)
    if missing:
        raise ValueError(f"no group given for samples: {sorted(missing)}")
    labels = sorted({groups[c] for c in counts.columns})
    if len(labels) != 2:
        raise ValueError(f"exactly two groups are required, found {labels}")
    if reference not in labels:
        raise ValueError(f"reference {reference!r} is not one of {labels}")
    other = next(v for v in labels if v != reference)

    ref_cols = [c for c in counts.columns if groups[c] == reference]
    oth_cols = [c for c in counts.columns if groups[c] == other]
    if len(ref_cols) < 2 or len(oth_cols) < 2:
        raise ValueError(
            f"each group needs at least two samples; got {len(ref_cols)} and "
            f"{len(oth_cols)}. With one replicate the within-group variance is "
            "unestimable and a p-value would be meaningless."
        )

    a = counts[ref_cols].to_numpy(dtype=float)
    b = counts[oth_cols].to_numpy(dtype=float)

    log_a = np.log2(a + prior)
    log_b = np.log2(b + prior)

    # Welch: group variances are not assumed equal, which they rarely are.
    stat, pval = stats.ttest_ind(log_b, log_a, axis=1, equal_var=False)
    pval = np.nan_to_num(pval, nan=1.0)

    lfc = log2_fold_change(a, b, prior=prior)
    padj = benjamini_hochberg(pval)

    table = pd.DataFrame({
        "gene": counts.index,
        "base_mean": (a.mean(axis=1) + b.mean(axis=1)) / 2,
        "mean_reference": a.mean(axis=1),
        "mean_other": b.mean(axis=1),
        "log2fc": lfc,
        "stat": stat,
        "pvalue": pval,
        "padj": padj,
    }).set_index("gene")

    return DEResult(table=table, n_tested=len(table),
                    n_filtered_out=n_filtered_out, alpha=alpha,
                    correction="benjamini-hochberg", lfc_threshold=lfc_threshold)
