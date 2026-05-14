"""
tune_weights.py
---------------
Grid search over the four main feature weights (top, middle, base, accord).
Rebuilds the feature matrix for each cell, re-runs evaluation, and ranks the
cells by P@5.

The default grid is 3x3x3x3 = 81 cells, matching the report. Each cell takes
a few seconds on a laptop CPU, so the whole sweep finishes in a few minutes.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import pandas as pd

from features import DEFAULT_WEIGHTS, build_features
from evaluate import (
    build_pairs_from_family,
    evaluate_index,
    load_pairs_from_csv,
)


# 3-value grids per knob. Trim if you want a faster run.
GRID = {
    "top":    [0.7, 1.0, 1.3],
    "middle": [0.5, 0.7, 0.9],
    "base":   [0.3, 0.5, 0.7],
    "accord": [0.8, 1.0, 1.3],
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Grid-search feature weights.")
    parser.add_argument("--parquet", type=str,
                        default="data/processed/fragrances.parquet")
    parser.add_argument("--pairs", type=str, default=None)
    parser.add_argument("--n-anchors", type=int, default=50)
    parser.add_argument("--n-positives", type=int, default=5)
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="eval/tune_results.csv")
    args = parser.parse_args()

    df = pd.read_parquet(args.parquet)

    if args.pairs:
        pairs = load_pairs_from_csv(df, Path(args.pairs))
    else:
        pairs = build_pairs_from_family(df,
                                        n_anchors=args.n_anchors,
                                        n_positives=args.n_positives,
                                        seed=args.seed)

    combos = list(itertools.product(*GRID.values()))
    keys = list(GRID.keys())
    print(f"Sweeping {len(combos)} cells × {len(pairs)} anchors\n")

    rows = []
    t_start = time.perf_counter()
    for n, vals in enumerate(combos, 1):
        weights = {**DEFAULT_WEIGHTS, **dict(zip(keys, vals))}
        # Build feature matrix into a temp location so we don't clobber the
        # main one used by the demo.
        X, meta = build_features(
            args.parquet,
            out_matrix="data/processed/_tune_matrix.npz",
            out_meta="data/processed/_tune_meta.json",
            weights=weights,
        )
        metrics = evaluate_index(X, pairs, k=args.k)
        row = {**dict(zip(keys, vals)), **metrics}
        rows.append(row)
        print(f"  [{n:>2}/{len(combos)}]  "
              f"top={vals[0]:.1f} mid={vals[1]:.1f} base={vals[2]:.1f} acc={vals[3]:.1f}  "
              f"P@5={metrics['precision_at_k']:.3f}  MRR={metrics['mrr']:.3f}")

    elapsed = time.perf_counter() - t_start

    results = pd.DataFrame(rows)
    results = results.sort_values("precision_at_k", ascending=False).reset_index(drop=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out, index=False)

    print(f"\nDone in {elapsed:.1f}s → {args.out}")
    print("\nTop 5 weight configurations by P@5:")
    print(results.head().to_string(index=False))


if __name__ == "__main__":
    main()
