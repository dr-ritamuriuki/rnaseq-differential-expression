"""Command line interface: normalise a count matrix and test for differences."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .normalise import filter_low_counts, normalise
from .test_de import differential_expression


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="rnadge", description=__doc__)
    p.add_argument("counts", type=Path,
                   help="CSV of raw counts: genes in rows, samples in columns")
    p.add_argument("design", type=Path,
                   help="CSV with columns: sample, group")
    p.add_argument("--reference", required=True, help="the baseline group")
    p.add_argument("--method", default="median-of-ratios",
                   choices=["median-of-ratios", "total-count"])
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--lfc-threshold", type=float, default=0.0)
    p.add_argument("--min-count", type=int, default=10)
    p.add_argument("--out", type=Path, default=Path("de_results.csv"))
    p.add_argument("--summary", type=Path, help="write the JSON summary here")
    args = p.parse_args(argv)

    counts = pd.read_csv(args.counts, index_col=0)
    design = pd.read_csv(args.design)
    for col in ("sample", "group"):
        if col not in design.columns:
            raise SystemExit(f"design file needs a '{col}' column")
    groups = dict(zip(design["sample"].astype(str), design["group"].astype(str)))

    kept = filter_low_counts(counts, min_count=args.min_count)
    norm = normalise(kept, method=args.method)
    res = differential_expression(norm, groups, reference=args.reference,
                                  alpha=args.alpha,
                                  lfc_threshold=args.lfc_threshold,
                                  n_filtered_out=len(counts) - len(kept))

    res.table.sort_values("padj").to_csv(args.out)
    summary = {"normalisation": args.method, **res.summary()}
    text = json.dumps(summary, indent=2)
    if args.summary:
        args.summary.write_text(text)
    print(text)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
