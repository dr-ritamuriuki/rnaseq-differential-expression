#!/usr/bin/env python3
"""Three experiments: normalisation choice, replicate count, and FDR calibration."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rnadge import (
    differential_expression,
    filter_low_counts,
    normalise,
    simulate_counts,
)

ROOT = Path(__file__).resolve().parents[1]
FIGDIR = ROOT / "figures"
FIGDIR.mkdir(exist_ok=True)

TEAL, CORAL, BLUE, PURPLE = "#0a8f80", "#e0562f", "#3a63d0", "#8b4bb5"


def run_once(method: str = "median-of-ratios", **kw) -> dict:
    data = simulate_counts(**kw)
    kept = filter_low_counts(data.counts)
    norm = normalise(kept, method=method)
    res = differential_expression(norm, data.groups, reference="control",
                                  n_filtered_out=len(data.counts) - len(kept))
    found = set(res.significant.index)
    true = data.truly_de
    tp = len(found & true)
    fp = len(found - true)
    return {
        "called": len(found),
        "true_positives": tp,
        "false_positives": fp,
        "recall": tp / len(true) if true else float("nan"),
        "precision": tp / len(found) if found else float("nan"),
        "fdr_observed": fp / len(found) if found else 0.0,
        "tested": res.n_tested,
    }


def main() -> None:
    # Experiment 1: normalisation, when a few genes dominate one group.
    norm_rows = []
    for share in (0.0, 0.3, 0.6):
        for method in ("median-of-ratios", "total-count"):
            vals = [run_once(method=method, n_genes=4000, lfc_scale=1.5,
                             dominant_genes=5, dominant_share=share, seed=s)
                    for s in (1, 2, 3)]
            norm_rows.append({
                "dominant_share": share,
                "method": method,
                "recall": float(np.mean([v["recall"] for v in vals])),
                "precision": float(np.mean([v["precision"] for v in vals])),
                "false_positives": float(np.mean([v["false_positives"] for v in vals])),
            })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.2))
    shares = [0.0, 0.3, 0.6]
    for method, colour in (("median-of-ratios", TEAL), ("total-count", CORAL)):
        rows = [r for r in norm_rows if r["method"] == method]
        ax1.plot(shares, [r["precision"] for r in rows], "o-", lw=2, ms=7,
                 color=colour, label=method)
        ax2.plot(shares, [r["false_positives"] for r in rows], "o-", lw=2, ms=7,
                 color=colour, label=method)
    ax1.set_xlabel("share of library taken by 5 dominant genes")
    ax1.set_ylabel("precision")
    ax1.set_title("Precision as a few genes take over")
    ax2.set_xlabel("share of library taken by 5 dominant genes")
    ax2.set_ylabel("false positives")
    ax2.set_title("False positives manufactured by the wrong normalisation")
    for ax in (ax1, ax2):
        ax.legend(frameon=False, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig1_normalisation.png", dpi=150)
    plt.close(fig)

    # Experiment 2: how many replicates the test actually needs.
    reps = (3, 4, 6, 8, 12)
    power_rows = []
    for n in reps:
        vals = [run_once(n_genes=3000, n_per_group=n, lfc_scale=1.5, seed=s)
                for s in (1, 2, 3)]
        power_rows.append({
            "n_per_group": n,
            "recall": float(np.mean([v["recall"] for v in vals])),
            "recall_sd": float(np.std([v["recall"] for v in vals])),
            "precision": float(np.mean([v["precision"] for v in vals])),
            "called": float(np.mean([v["called"] for v in vals])),
        })

    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.errorbar(reps, [r["recall"] for r in power_rows],
                yerr=[r["recall_sd"] for r in power_rows],
                marker="o", ms=8, lw=2.2, capsize=4, color=TEAL, label="recall")
    ax.plot(reps, [r["precision"] for r in power_rows], "s--", ms=7, lw=2,
            color=BLUE, label="precision")
    ax.set_xlabel("replicates per group")
    ax.set_ylabel("fraction")
    ax.set_ylim(0, 1.05)
    ax.set_title("What a Welch t-test on log counts can and cannot find")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig2_power.png", dpi=150)
    plt.close(fig)

    # Experiment 3: is the FDR actually controlled on null data?
    null_calls = []
    for s in range(8):
        d = simulate_counts(n_genes=3000, de_fraction=0.0, seed=100 + s)
        kept = filter_low_counts(d.counts)
        res = differential_expression(normalise(kept), d.groups, reference="control")
        null_calls.append(len(res.significant) / res.n_tested)

    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.bar(range(len(null_calls)), null_calls, color=PURPLE, width=0.6)
    ax.axhline(0.05, color=CORAL, lw=2, ls="--", label="nominal alpha = 0.05")
    ax.set_xlabel("replicate dataset (no true differential expression)")
    ax.set_ylabel("fraction of genes called significant")
    ax.set_ylim(0, 0.06)
    ax.set_title("False discovery rate on data with nothing to find")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig3_null.png", dpi=150)
    plt.close(fig)

    results = {
        "normalisation": norm_rows,
        "power_by_replicates": power_rows,
        "null_false_positive_rate_mean": round(float(np.mean(null_calls)), 5),
        "null_false_positive_rate_max": round(float(np.max(null_calls)), 5),
        "null_datasets": len(null_calls),
    }
    (ROOT / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
