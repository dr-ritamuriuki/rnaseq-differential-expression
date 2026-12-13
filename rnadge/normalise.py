"""Library-size normalisation for count data.

The single most consequential step in a differential expression analysis, and the
easiest to get wrong. Dividing by total counts seems natural and is wrong when a
handful of genes dominate the library: those genes then drag every other gene's
normalised value down, manufacturing differential expression that is not there.

Both the naive method and the median-of-ratios method are implemented, because
the comparison between them is the argument for using the second.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _as_matrix(counts: pd.DataFrame) -> np.ndarray:
    if counts.empty:
        raise ValueError("count matrix is empty")
    values = counts.to_numpy(dtype=float)
    if np.any(values < 0):
        raise ValueError("counts must not be negative")
    if not np.all(np.isfinite(values)):
        raise ValueError("count matrix contains non-finite values")
    return values


def total_count_factors(counts: pd.DataFrame) -> pd.Series:
    """Size factors from column totals. Included to be compared against, not used."""
    values = _as_matrix(counts)
    totals = values.sum(axis=0)
    if np.any(totals <= 0):
        raise ValueError("every sample must have at least one count")
    return pd.Series(totals / np.exp(np.mean(np.log(totals))), index=counts.columns)


def median_of_ratios_factors(counts: pd.DataFrame) -> pd.Series:
    """Size factors by the median-of-ratios method.

    A reference 'pseudo-sample' is formed from the geometric mean of each gene
    across samples. Each sample's size factor is the median of its ratios to that
    reference, taken over genes expressed everywhere. The median is what makes it
    robust: a few enormously expressed genes move the mean and not the median.
    """
    values = _as_matrix(counts)
    with np.errstate(divide="ignore"):
        log_counts = np.log(values)
    # Genes with a zero in any sample cannot contribute a finite geometric mean.
    usable = np.all(np.isfinite(log_counts), axis=1)
    if usable.sum() < 10:
        raise ValueError(
            f"only {int(usable.sum())} genes are detected in every sample; "
            "median-of-ratios needs a reasonable set of commonly expressed genes"
        )
    log_ref = np.mean(log_counts[usable], axis=1, keepdims=True)
    log_ratios = log_counts[usable] - log_ref
    factors = np.exp(np.median(log_ratios, axis=0))
    factors = factors / np.exp(np.mean(np.log(factors)))
    return pd.Series(factors, index=counts.columns)


def normalise(counts: pd.DataFrame, method: str = "median-of-ratios") -> pd.DataFrame:
    """Divide counts by size factors. method is 'median-of-ratios' or 'total-count'."""
    if method == "median-of-ratios":
        factors = median_of_ratios_factors(counts)
    elif method == "total-count":
        factors = total_count_factors(counts)
    else:
        raise ValueError("method must be 'median-of-ratios' or 'total-count'")
    return counts.div(factors, axis=1)


def filter_low_counts(counts: pd.DataFrame, min_count: int = 10,
                      min_samples: int = 2) -> pd.DataFrame:
    """Drop genes too lowly expressed to test.

    This is not cosmetic. Testing genes with almost no reads costs statistical
    power through the multiple-testing correction while having no chance of
    reaching significance, so removing them makes the surviving tests stronger.
    """
    if min_samples > counts.shape[1]:
        raise ValueError("min_samples exceeds the number of samples")
    keep = (counts >= min_count).sum(axis=1) >= min_samples
    return counts.loc[keep]
