"""Tests for rnadge."""
from __future__ import annotations

from itertools import pairwise

import numpy as np
import pandas as pd
import pytest

from rnadge import (
    benjamini_hochberg,
    differential_expression,
    filter_low_counts,
    log2_fold_change,
    median_of_ratios_factors,
    normalise,
    simulate_counts,
    total_count_factors,
)


def simple_counts(n_genes: int = 40) -> pd.DataFrame:
    """A small but well-formed matrix: median-of-ratios needs enough shared genes."""
    rng = np.random.default_rng(7)
    base = rng.integers(80, 400, size=n_genes)
    return pd.DataFrame(
        {"a1": base, "a2": base + 10, "b1": base * 2, "b2": base * 2 + 10},
        index=[f"g{i}" for i in range(n_genes)],
    )


# --- normalisation ----------------------------------------------------------

def test_size_factors_have_geometric_mean_one():
    f = median_of_ratios_factors(simple_counts())
    assert np.exp(np.mean(np.log(f.to_numpy()))) == pytest.approx(1.0)


def test_a_doubled_library_gets_a_size_factor_of_about_two():
    counts = pd.DataFrame({"a": [100] * 50, "b": [200] * 50})
    f = median_of_ratios_factors(counts)
    assert f["b"] / f["a"] == pytest.approx(2.0, rel=1e-6)


def test_median_of_ratios_resists_a_few_dominant_genes():
    """The property that justifies the method over dividing by the total."""
    rng = np.random.default_rng(0)
    base = rng.integers(50, 150, size=500)
    a = pd.Series(base, index=[f"g{i}" for i in range(500)])
    b = a.copy()
    # Three genes explode in sample b; everything else is unchanged.
    b.iloc[:3] = 500_000
    counts = pd.DataFrame({"a": a, "b": b})

    mor = median_of_ratios_factors(counts)
    tot = total_count_factors(counts)
    # The true relative library composition of the other 497 genes is identical.
    assert mor["b"] / mor["a"] == pytest.approx(1.0, abs=0.05)
    assert tot["b"] / tot["a"] > 5


def test_normalise_rejects_an_unknown_method():
    with pytest.raises(ValueError):
        normalise(simple_counts(), method="quantile")


def test_negative_counts_raise():
    bad = simple_counts()
    bad.iloc[0, 0] = -1
    with pytest.raises(ValueError):
        median_of_ratios_factors(bad)


def test_empty_matrix_raises():
    with pytest.raises(ValueError):
        median_of_ratios_factors(pd.DataFrame())


def test_too_few_commonly_expressed_genes_raises():
    counts = pd.DataFrame({"a": [10, 0, 0], "b": [0, 10, 0]})
    with pytest.raises(ValueError, match="detected in every sample"):
        median_of_ratios_factors(counts)


def test_a_sample_with_no_counts_raises():
    counts = pd.DataFrame({"a": [10, 20], "b": [0, 0]})
    with pytest.raises(ValueError):
        total_count_factors(counts)


def test_filtering_removes_low_genes():
    counts = pd.DataFrame({"a": [100, 1], "b": [100, 0]}, index=["keep", "drop"])
    out = filter_low_counts(counts, min_count=10, min_samples=2)
    assert list(out.index) == ["keep"]


def test_filter_rejects_impossible_min_samples():
    with pytest.raises(ValueError):
        filter_low_counts(simple_counts(), min_samples=99)


# --- multiple testing --------------------------------------------------------

def test_bh_leaves_a_single_p_value_unchanged():
    assert benjamini_hochberg(np.array([0.03]))[0] == pytest.approx(0.03)


def test_bh_is_monotonic():
    p = np.array([0.001, 0.008, 0.02, 0.04, 0.2, 0.9])
    adj = benjamini_hochberg(p)
    assert all(b >= a for a, b in pairwise(adj))


def test_bh_never_exceeds_one():
    adj = benjamini_hochberg(np.array([0.9, 0.95, 0.99]))
    assert adj.max() <= 1.0


def test_bh_matches_a_hand_computed_case():
    p = np.array([0.01, 0.02, 0.03, 0.04, 0.05])
    adj = benjamini_hochberg(p)
    assert adj[0] == pytest.approx(0.05)
    assert adj[-1] == pytest.approx(0.05)


def test_bh_rejects_values_outside_zero_one():
    with pytest.raises(ValueError):
        benjamini_hochberg(np.array([1.5]))


def test_bh_of_nothing_is_nothing():
    assert benjamini_hochberg(np.array([])).size == 0


# --- fold change -------------------------------------------------------------

def test_fold_change_of_a_doubling_is_one():
    a = np.array([[100.0, 100.0]])
    b = np.array([[201.0, 201.0]])
    assert log2_fold_change(a, b, prior=1.0)[0] == pytest.approx(1.0, abs=0.01)


def test_the_prior_bounds_a_zero_group():
    a = np.array([[0.0, 0.0]])
    b = np.array([[10.0, 10.0]])
    v = log2_fold_change(a, b, prior=1.0)[0]
    assert np.isfinite(v)


# --- differential expression --------------------------------------------------

def test_one_replicate_per_group_is_refused():
    counts = pd.DataFrame({"a1": [100, 200], "b1": [200, 400]})
    with pytest.raises(ValueError, match="at least two samples"):
        differential_expression(counts, {"a1": "a", "b1": "b"}, reference="a")


def test_three_groups_are_refused():
    counts = pd.DataFrame({"a1": [1, 2], "a2": [1, 2], "b1": [1, 2],
                           "b2": [1, 2], "c1": [1, 2], "c2": [1, 2]})
    groups = {"a1": "a", "a2": "a", "b1": "b", "b2": "b", "c1": "c", "c2": "c"}
    with pytest.raises(ValueError, match="exactly two groups"):
        differential_expression(counts, groups, reference="a")


def test_an_unknown_reference_is_refused():
    counts = simple_counts()
    groups = {"a1": "a", "a2": "a", "b1": "b", "b2": "b"}
    with pytest.raises(ValueError, match="reference"):
        differential_expression(counts, groups, reference="z")


def test_a_missing_sample_label_is_refused():
    counts = simple_counts()
    with pytest.raises(ValueError, match="no group given"):
        differential_expression(counts, {"a1": "a"}, reference="a")


def test_a_clearly_changed_gene_is_detected():
    data = simulate_counts(n_genes=2000, de_fraction=0.1, lfc_scale=1.5, seed=1)
    norm = normalise(filter_low_counts(data.counts))
    res = differential_expression(norm, data.groups, reference="control")
    found = set(res.significant.index)
    recovered = found & data.truly_de
    # Recall is modest by design: a Welch t-test on six replicates per group is
    # not DESeq2, and the README says so. What must hold is that the hits are
    # overwhelmingly real.
    assert len(recovered) > 0.25 * len(data.truly_de)
    assert len(recovered) / max(len(found), 1) > 0.85


def test_fold_change_sign_matches_the_truth():
    data = simulate_counts(n_genes=2000, de_fraction=0.1, lfc_scale=1.5, seed=2)
    norm = normalise(filter_low_counts(data.counts))
    res = differential_expression(norm, data.groups, reference="control")
    sig = res.significant
    shared = [g for g in sig.index if g in data.truly_de]
    agree = sum(1 for g in shared
                if np.sign(sig.loc[g, "log2fc"]) == np.sign(data.true_lfc[g]))
    assert agree / max(len(shared), 1) > 0.9


def test_summary_reports_the_decisions_made():
    data = simulate_counts(n_genes=1000, seed=3)
    kept = filter_low_counts(data.counts)
    res = differential_expression(normalise(kept), data.groups,
                                  reference="control",
                                  n_filtered_out=len(data.counts) - len(kept))
    s = res.summary()
    assert s["correction"] == "benjamini-hochberg"
    assert s["genes_tested"] == len(kept)
    assert s["genes_filtered_before_testing"] == len(data.counts) - len(kept)
    assert s["significant"] == s["significant_up"] + s["significant_down"]


def test_an_lfc_threshold_reduces_the_hit_list():
    data = simulate_counts(n_genes=2000, lfc_scale=1.5, seed=4)
    norm = normalise(filter_low_counts(data.counts))
    loose = differential_expression(norm, data.groups, reference="control")
    strict = differential_expression(norm, data.groups, reference="control",
                                     lfc_threshold=1.0)
    assert len(strict.significant) <= len(loose.significant)


def test_null_data_yields_few_false_positives():
    """With no real effects the FDR procedure should hold roughly at alpha."""
    data = simulate_counts(n_genes=3000, de_fraction=0.0, seed=5)
    norm = normalise(filter_low_counts(data.counts))
    res = differential_expression(norm, data.groups, reference="control")
    assert len(res.significant) < 0.02 * res.n_tested


def test_a_different_seed_changes_the_data():
    a = simulate_counts(n_genes=500, seed=1)
    b = simulate_counts(n_genes=500, seed=2)
    assert not a.counts.equals(b.counts)
