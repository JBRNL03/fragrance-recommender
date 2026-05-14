"""
features.py
-----------
Builds the sparse feature matrix from the preprocessed parquet file.

ENCODING (per fragrance, ~529-dim):
    top notes    : multi-hot over note vocabulary, weight 1.0
    middle notes : multi-hot, weight 0.7
    base notes   : multi-hot, weight 0.5
    accords      : multi-hot, weight 1.0
    season       : one-hot (4 dims)
    gender       : one-hot (3 dims)
    longevity    : scalar, min-max scaled
    rating       : scalar, min-max scaled

The per-position note weights are the heart of the model: top notes (which
you smell first) are weighted more heavily than base notes (which linger),
which means two fragrances with the same TOP note count as more similar than
two with the same BASE note. The accord channel adds a coarser, higher-level
similarity signal on top.

Output:
    data/processed/feature_matrix.npz  (scipy sparse CSR)
    data/processed/feature_meta.json   (vocabulary, weights, column slices)
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse


# Default weights from the project report.
DEFAULT_WEIGHTS = {
    "top":    1.0,
    "middle": 0.7,
    "base":   0.5,
    "accord": 1.0,
    "season": 0.5,
    "gender": 0.5,
    "scalar": 0.3,   # for longevity + rating
}

LIST_COLUMNS = ["top_notes", "middle_notes", "base_notes", "accords"]


@dataclass
class FeatureMeta:
    """Everything needed to (a) interpret the matrix and (b) build query
    vectors for cold-start profile lookups."""
    note_vocab: list[str]
    accord_vocab: list[str]
    seasons: list[str]
    genders: list[str]
    weights: dict[str, float]
    # Column slice (start, end) for each feature block, in matrix column order.
    slices: dict[str, tuple[int, int]]
    longevity_min: float
    longevity_max: float
    rating_min: float
    rating_max: float

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, s: str) -> "FeatureMeta":
        d = json.loads(s)
        d["slices"] = {k: tuple(v) for k, v in d["slices"].items()}
        return cls(**d)

    @property
    def n_features(self) -> int:
        return max(end for _, end in self.slices.values())


def _build_vocab(df: pd.DataFrame, cols: list[str]) -> list[str]:
    seen: set[str] = set()
    for col in cols:
        for tokens in df[col]:
            seen.update(tokens)
    return sorted(seen)


def _multi_hot(tokens_list: pd.Series,
               vocab: list[str],
               weight: float) -> sparse.csr_matrix:
    """Return an (n_rows × |vocab|) CSR multi-hot matrix scaled by `weight`."""
    idx = {tok: i for i, tok in enumerate(vocab)}
    rows, cols = [], []
    for r, tokens in enumerate(tokens_list):
        for t in tokens:
            j = idx.get(t)
            if j is not None:
                rows.append(r)
                cols.append(j)
    data = np.full(len(rows), weight, dtype=np.float32)
    return sparse.csr_matrix(
        (data, (rows, cols)),
        shape=(len(tokens_list), len(vocab)),
        dtype=np.float32,
    )


def _one_hot(values: pd.Series,
             categories: list[str],
             weight: float) -> sparse.csr_matrix:
    idx = {c: i for i, c in enumerate(categories)}
    rows, cols = [], []
    for r, v in enumerate(values):
        j = idx.get(v)
        if j is not None:
            rows.append(r)
            cols.append(j)
    data = np.full(len(rows), weight, dtype=np.float32)
    return sparse.csr_matrix(
        (data, (rows, cols)),
        shape=(len(values), len(categories)),
        dtype=np.float32,
    )


def _minmax_scalar(s: pd.Series, weight: float) -> tuple[sparse.csr_matrix, float, float]:
    arr = s.to_numpy(dtype=np.float32)
    lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
    if hi - lo < 1e-9:
        scaled = np.zeros_like(arr)
    else:
        scaled = (arr - lo) / (hi - lo)
    scaled = scaled * weight
    return sparse.csr_matrix(scaled.reshape(-1, 1), dtype=np.float32), lo, hi


def build_features(parquet: str | Path = "data/processed/fragrances.parquet",
                   out_matrix: str | Path = "data/processed/feature_matrix.npz",
                   out_meta: str | Path = "data/processed/feature_meta.json",
                   weights: dict[str, float] | None = None
                   ) -> tuple[sparse.csr_matrix, FeatureMeta]:
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    df = pd.read_parquet(parquet)

    note_vocab   = _build_vocab(df, ["top_notes", "middle_notes", "base_notes"])
    accord_vocab = _build_vocab(df, ["accords"])
    seasons      = sorted({s for s in df["season"].dropna().unique()})
    genders      = sorted({g for g in df["gender"].dropna().unique()})

    blocks: list[sparse.csr_matrix] = []
    slices: dict[str, tuple[int, int]] = {}
    cursor = 0

    def add(name: str, m: sparse.csr_matrix) -> None:
        nonlocal cursor
        blocks.append(m)
        slices[name] = (cursor, cursor + m.shape[1])
        cursor += m.shape[1]

    add("top",    _multi_hot(df["top_notes"],    note_vocab,   w["top"]))
    add("middle", _multi_hot(df["middle_notes"], note_vocab,   w["middle"]))
    add("base",   _multi_hot(df["base_notes"],   note_vocab,   w["base"]))
    add("accord", _multi_hot(df["accords"],      accord_vocab, w["accord"]))
    add("season", _one_hot(df["season"], seasons, w["season"]))
    add("gender", _one_hot(df["gender"], genders, w["gender"]))

    long_mat, long_lo, long_hi = _minmax_scalar(df["longevity"], w["scalar"])
    rating_mat, rate_lo, rate_hi = _minmax_scalar(df["rating"],  w["scalar"])
    add("longevity", long_mat)
    add("rating",    rating_mat)

    X = sparse.hstack(blocks, format="csr", dtype=np.float32)

    meta = FeatureMeta(
        note_vocab=note_vocab,
        accord_vocab=accord_vocab,
        seasons=seasons,
        genders=genders,
        weights=w,
        slices=slices,
        longevity_min=long_lo, longevity_max=long_hi,
        rating_min=rate_lo,    rating_max=rate_hi,
    )

    out_matrix = Path(out_matrix); out_matrix.parent.mkdir(parents=True, exist_ok=True)
    out_meta   = Path(out_meta);   out_meta.parent.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(out_matrix, X)
    out_meta.write_text(meta.to_json())

    print(f"Built feature matrix {X.shape} (nnz={X.nnz}) → {out_matrix}")
    print(f"  note vocab:   {len(note_vocab)}")
    print(f"  accord vocab: {len(accord_vocab)}")
    print(f"  total dims:   {meta.n_features}")
    return X, meta


def load_features(matrix_path: str | Path = "data/processed/feature_matrix.npz",
                  meta_path: str | Path   = "data/processed/feature_meta.json"
                  ) -> tuple[sparse.csr_matrix, FeatureMeta]:
    X = sparse.load_npz(matrix_path)
    meta = FeatureMeta.from_json(Path(meta_path).read_text())
    return X, meta


def build_query_vector(meta: FeatureMeta,
                       top: list[str] | None = None,
                       middle: list[str] | None = None,
                       base: list[str] | None = None,
                       accords: list[str] | None = None,
                       season: str | None = None,
                       gender: str | None = None,
                       ) -> sparse.csr_matrix:
    """Construct a synthetic query vector matching the matrix's encoding.
    Used by the 'Build my scent profile' tab in the Streamlit demo."""
    n = meta.n_features
    row = np.zeros(n, dtype=np.float32)

    def _set_multi(tokens: list[str] | None, vocab: list[str],
                   slot: str, weight: float) -> None:
        if not tokens:
            return
        start, _ = meta.slices[slot]
        idx = {t: i for i, t in enumerate(vocab)}
        for t in tokens:
            j = idx.get(t.lower().strip())
            if j is not None:
                row[start + j] = weight

    w = meta.weights
    _set_multi(top,     meta.note_vocab,   "top",    w["top"])
    _set_multi(middle,  meta.note_vocab,   "middle", w["middle"])
    _set_multi(base,    meta.note_vocab,   "base",   w["base"])
    _set_multi(accords, meta.accord_vocab, "accord", w["accord"])

    if season:
        start, _ = meta.slices["season"]
        if season in meta.seasons:
            row[start + meta.seasons.index(season)] = w["season"]
    if gender:
        start, _ = meta.slices["gender"]
        if gender in meta.genders:
            row[start + meta.genders.index(gender)] = w["gender"]

    return sparse.csr_matrix(row.reshape(1, -1))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build feature matrix.")
    parser.add_argument("--parquet", type=str,
                        default="data/processed/fragrances.parquet")
    parser.add_argument("--out-matrix", type=str,
                        default="data/processed/feature_matrix.npz")
    parser.add_argument("--out-meta", type=str,
                        default="data/processed/feature_meta.json")
    args = parser.parse_args()
    build_features(args.parquet, args.out_matrix, args.out_meta)


if __name__ == "__main__":
    main()
