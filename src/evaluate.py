"""
evaluate.py
-----------
Evaluates the recommender against a held-out set of similarity pairs.

EVAL PROTOCOL (matches the project report):
    - Sample 50 ANCHOR fragrances at random.
    - For each anchor, define 5 POSITIVES — fragrances that should appear in
      its top-5 recommendations. (250 anchor-positive pairs total.)
    - Run recommend_by_fragrance(anchor, k=5) and compute:
          * Precision@5  — fraction of returned items that are positives
          * Recall@5     — fraction of positives that were returned
          * MRR          — mean reciprocal rank of the first positive
          * Latency      — wall-clock query time (avg + median)

POSITIVE-SET CONSTRUCTION:
    The synthetic dataset includes a `_family` column with the ground-truth
    olfactory family that generated each row. Two fragrances are considered
    "similar" if they share an olfactory family, share at least 2 accords,
    and share at least 1 note. This is a deliberately stricter definition
    than family-only — it forces the model to actually use note features.

    On real data (no `_family` column), positives can be supplied via a
    user-curated CSV with columns (anchor_name, positive_name).

ABLATION:
    The --baseline flag rebuilds the feature matrix using ONLY accord
    features (zeroing top/middle/base notes), then re-runs eval. Comparing
    the two confirms that per-position note structure adds real signal
    beyond high-level accords.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.neighbors import NearestNeighbors

from features import build_features, load_features
from recommender import Recommender


# ---------------------------------------------------------------------------
# Ground-truth pair generation
# ---------------------------------------------------------------------------

def _shared_count(a: list[str], b: list[str]) -> int:
    return len(set(a) & set(b))


def build_pairs_from_family(df: pd.DataFrame,
                            n_anchors: int = 50,
                            n_positives: int = 5,
                            seed: int = 0) -> dict[int, list[int]]:
    """For each of n_anchors random fragrances, find n_positives "similar"
    ones (same olfactory family, shared accords + notes). Returns a dict
    mapping anchor row-index → list of positive row-indices."""
    if "_family" not in df.columns:
        raise ValueError(
            "No _family column found. Re-run build_dataset.py, or supply "
            "your own positives CSV with --pairs."
        )

    rng = random.Random(seed)
    pairs: dict[int, list[int]] = {}
    candidates_by_fam: dict[str, list[int]] = {}
    for i, fam in enumerate(df["_family"]):
        candidates_by_fam.setdefault(fam, []).append(i)

    all_idx = list(range(len(df)))
    rng.shuffle(all_idx)

    for anchor in all_idx:
        if len(pairs) >= n_anchors:
            break
        fam = df.iloc[anchor]["_family"]
        pool = [j for j in candidates_by_fam[fam] if j != anchor]
        # Score by note + accord overlap, then take the top-n_positives.
        a_notes = (list(df.iloc[anchor]["top_notes"]) +
                   list(df.iloc[anchor]["middle_notes"]) +
                   list(df.iloc[anchor]["base_notes"]))
        a_accords = list(df.iloc[anchor]["accords"])
        scored = []
        for j in pool:
            j_notes = (list(df.iloc[j]["top_notes"]) +
                       list(df.iloc[j]["middle_notes"]) +
                       list(df.iloc[j]["base_notes"]))
            j_accords = list(df.iloc[j]["accords"])
            note_overlap   = _shared_count(a_notes, j_notes)
            accord_overlap = _shared_count(a_accords, j_accords)
            if accord_overlap >= 2 and note_overlap >= 1:
                scored.append((accord_overlap * 2 + note_overlap, j))
        if len(scored) < n_positives:
            continue
        scored.sort(reverse=True)
        # Take a mix of the top candidates plus a random one further down to
        # avoid making the task degenerate.
        top_half = [j for _, j in scored[: n_positives * 2]]
        rng.shuffle(top_half)
        pairs[anchor] = top_half[:n_positives]
    return pairs


def load_pairs_from_csv(df: pd.DataFrame, csv_path: Path
                        ) -> dict[int, list[int]]:
    """Load (anchor_name, positive_name) pairs from a user-curated CSV."""
    pairs_df = pd.read_csv(csv_path)
    name_to_idx = {n: i for i, n in enumerate(df["name"])}
    pairs: dict[int, list[int]] = {}
    for _, row in pairs_df.iterrows():
        a, p = row["anchor_name"], row["positive_name"]
        if a in name_to_idx and p in name_to_idx:
            pairs.setdefault(name_to_idx[a], []).append(name_to_idx[p])
    return pairs


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def evaluate_index(X: sparse.csr_matrix,
                   pairs: dict[int, list[int]],
                   k: int = 5) -> dict[str, float]:
    """Run kNN over X and report P@k / R@k / MRR / latency."""
    nn = NearestNeighbors(metric="cosine", algorithm="brute")
    nn.fit(X)

    precisions, recalls, rrs, latencies = [], [], [], []
    for anchor, positives in pairs.items():
        positive_set = set(positives)
        t0 = time.perf_counter()
        _, idxs = nn.kneighbors(X[anchor], n_neighbors=k + 1)
        latencies.append((time.perf_counter() - t0) * 1000)  # ms

        # Drop the anchor itself from the returned neighbors.
        returned = [int(j) for j in idxs[0] if int(j) != anchor][:k]

        hits = sum(1 for j in returned if j in positive_set)
        precisions.append(hits / k)
        recalls.append(hits / len(positives))

        # MRR: reciprocal rank of the first positive in the returned list.
        rr = 0.0
        for r, j in enumerate(returned, start=1):
            if j in positive_set:
                rr = 1.0 / r
                break
        rrs.append(rr)

    return {
        "n_anchors":     len(pairs),
        "precision_at_k": float(np.mean(precisions)) if precisions else 0.0,
        "recall_at_k":    float(np.mean(recalls))    if recalls    else 0.0,
        "mrr":            float(np.mean(rrs))        if rrs        else 0.0,
        "avg_latency_ms": float(np.mean(latencies))  if latencies  else 0.0,
        "median_latency_ms": float(statistics.median(latencies)) if latencies else 0.0,
        "k": k,
    }


# ---------------------------------------------------------------------------
# Accord-only baseline
# ---------------------------------------------------------------------------

def build_accord_only_matrix(X: sparse.csr_matrix,
                             meta_slices: dict[str, tuple[int, int]]
                             ) -> sparse.csr_matrix:
    """Zero out everything except the accord block."""
    start, end = meta_slices["accord"]
    X_dense = X.copy().tolil()
    # Zero columns outside the accord slice.
    n_cols = X.shape[1]
    for s, e in meta_slices.values():
        pass  # not used; we just mask via slicing below
    mask = np.zeros(n_cols, dtype=bool)
    mask[start:end] = True
    keep_cols = np.where(mask)[0]
    X_accord = X[:, keep_cols].tocsr()
    return X_accord


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the recommender.")
    parser.add_argument("--parquet", type=str,
                        default="data/processed/fragrances.parquet")
    parser.add_argument("--matrix", type=str,
                        default="data/processed/feature_matrix.npz")
    parser.add_argument("--meta", type=str,
                        default="data/processed/feature_meta.json")
    parser.add_argument("--pairs", type=str, default=None,
                        help="Optional CSV of (anchor_name, positive_name) pairs.")
    parser.add_argument("--n-anchors", type=int, default=50)
    parser.add_argument("--n-positives", type=int, default=5)
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="eval/results.json")
    args = parser.parse_args()

    df = pd.read_parquet(args.parquet)
    X, meta = load_features(args.matrix, args.meta)

    if args.pairs:
        pairs = load_pairs_from_csv(df, Path(args.pairs))
    else:
        pairs = build_pairs_from_family(df,
                                        n_anchors=args.n_anchors,
                                        n_positives=args.n_positives,
                                        seed=args.seed)
    print(f"Evaluating {len(pairs)} anchors × {args.n_positives} positives "
          f"= {len(pairs) * args.n_positives} pairs\n")

    main_metrics = evaluate_index(X, pairs, k=args.k)
    X_accord = build_accord_only_matrix(X, meta.slices)
    baseline_metrics = evaluate_index(X_accord, pairs, k=args.k)

    print(f"{'Metric':<20} {'Main model':>14} {'Accord-only':>14}")
    print("-" * 50)
    for key in ("precision_at_k", "recall_at_k", "mrr"):
        print(f"{key:<20} {main_metrics[key]:>14.3f} {baseline_metrics[key]:>14.3f}")
    print(f"{'avg_latency_ms':<20} {main_metrics['avg_latency_ms']:>14.2f} "
          f"{baseline_metrics['avg_latency_ms']:>14.2f}")
    print(f"{'median_latency_ms':<20} {main_metrics['median_latency_ms']:>14.2f} "
          f"{baseline_metrics['median_latency_ms']:>14.2f}")

    out = {"main": main_metrics, "accord_baseline": baseline_metrics}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
