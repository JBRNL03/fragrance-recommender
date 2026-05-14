"""
recommender.py
--------------
The main recommender. Wraps a NearestNeighbors index over the sparse feature
matrix and produces ranked recommendations with human-readable explanations.

Two query modes:

    recommend_by_fragrance(name, k)
        Look up an existing fragrance by name (case-insensitive partial
        match), then return its k nearest neighbors by cosine similarity.

    recommend_by_profile(top, middle, base, accords, season, gender, k)
        Build a synthetic query vector from a user-described scent profile
        (cold-start) and return its k nearest neighbors.

EXPLANATIONS:
    For each recommendation, we report the shared features that contributed
    most to the similarity. We compute the element-wise minimum of the two
    feature vectors (which is the per-feature shared mass), pick the largest
    contributors, and label them back into human-readable names like
    "bergamot (top), woody accord, citrus accord".
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.neighbors import NearestNeighbors

from features import FeatureMeta, build_query_vector, load_features


@dataclass
class Recommender:
    df: pd.DataFrame
    X: sparse.csr_matrix
    meta: FeatureMeta
    nn: NearestNeighbors

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def load(cls,
             parquet: str | Path = "data/processed/fragrances.parquet",
             matrix:  str | Path = "data/processed/feature_matrix.npz",
             meta:    str | Path = "data/processed/feature_meta.json"
             ) -> "Recommender":
        df = pd.read_parquet(parquet).reset_index(drop=True)
        X, m = load_features(matrix, meta)
        # We ask for k+1 because the nearest neighbor of any fragrance is
        # itself; we drop that downstream.
        nn = NearestNeighbors(metric="cosine", algorithm="brute")
        nn.fit(X)
        return cls(df=df, X=X, meta=m, nn=nn)

    # ------------------------------------------------------------------
    # Query API
    # ------------------------------------------------------------------

    def list_names(self) -> list[str]:
        """All fragrance names, useful for populating a dropdown."""
        return self.df["name"].tolist()

    def _find_index(self, query: str) -> int:
        """Case-insensitive lookup. Exact match wins; else first substring."""
        q = query.strip().lower()
        names_lower = self.df["name"].str.lower()
        exact = (names_lower == q)
        if exact.any():
            return int(np.flatnonzero(exact.values)[0])
        partial = names_lower.str.contains(q, regex=False)
        if partial.any():
            return int(np.flatnonzero(partial.values)[0])
        raise KeyError(f"No fragrance matches {query!r}")

    def recommend_by_fragrance(self, name: str, k: int = 5) -> pd.DataFrame:
        i = self._find_index(name)
        return self._neighbors(self.X[i], k=k, exclude={i})

    def recommend_by_profile(self,
                             top: list[str] | None = None,
                             middle: list[str] | None = None,
                             base: list[str] | None = None,
                             accords: list[str] | None = None,
                             season: str | None = None,
                             gender: str | None = None,
                             k: int = 5) -> pd.DataFrame:
        q = build_query_vector(
            self.meta,
            top=top, middle=middle, base=base, accords=accords,
            season=season, gender=gender,
        )
        if q.nnz == 0:
            raise ValueError("Profile is empty — choose at least one note or accord.")
        return self._neighbors(q, k=k, exclude=set())

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _neighbors(self,
                   query_vec: sparse.csr_matrix,
                   k: int,
                   exclude: set[int]) -> pd.DataFrame:
        n_fetch = k + len(exclude) + 1
        dists, idxs = self.nn.kneighbors(query_vec, n_neighbors=n_fetch)
        dists, idxs = dists[0], idxs[0]
        out_rows = []
        for d, i in zip(dists, idxs):
            if i in exclude:
                continue
            out_rows.append({
                "rank":       len(out_rows) + 1,
                "name":       self.df.iloc[i]["name"],
                "brand":      self.df.iloc[i]["brand"],
                "gender":     self.df.iloc[i]["gender"],
                "season":     self.df.iloc[i]["season"],
                "accords":    ", ".join(self.df.iloc[i]["accords"][:5]),
                "similarity": float(1.0 - d),
                "explanation": self._explain(query_vec, self.X[i]),
            })
            if len(out_rows) >= k:
                break
        return pd.DataFrame(out_rows)

    def _explain(self,
                 query_vec: sparse.csr_matrix,
                 neighbor_vec: sparse.csr_matrix,
                 top_n: int = 4) -> str:
        """Surface the shared features contributing most to similarity."""
        q = query_vec.toarray().ravel()
        n = neighbor_vec.toarray().ravel()
        shared = np.minimum(q, n)        # per-feature shared "mass"
        if not shared.any():
            return "(no shared features)"

        top_idx = np.argsort(shared)[::-1]
        labels: list[str] = []
        for j in top_idx:
            if shared[j] <= 0 or len(labels) >= top_n:
                break
            label = self._label_for_column(int(j))
            if label and label not in labels:
                labels.append(label)
        return "Shares " + ", ".join(labels) if labels else "(no shared features)"

    def _label_for_column(self, col: int) -> str | None:
        """Translate a matrix column index back into a human-readable label."""
        for slot, (start, end) in self.meta.slices.items():
            if start <= col < end:
                offset = col - start
                if slot in ("top", "middle", "base"):
                    return f"{self.meta.note_vocab[offset]} ({slot})"
                if slot == "accord":
                    return f"{self.meta.accord_vocab[offset]} accord"
                if slot == "season":
                    return f"{self.meta.seasons[offset]} season"
                if slot == "gender":
                    return f"{self.meta.genders[offset]}"
                if slot in ("longevity", "rating"):
                    return slot
        return None


def main() -> None:
    """CLI smoke-test: print top-5 for a random fragrance."""
    import argparse, random
    parser = argparse.ArgumentParser(description="Quick recommender smoke test.")
    parser.add_argument("--query", type=str, default=None,
                        help="Fragrance name or substring (random if omitted).")
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args()

    r = Recommender.load()
    query = args.query or random.choice(r.list_names())
    print(f"Query: {query}\n")
    out = r.recommend_by_fragrance(query, k=args.k)
    for _, row in out.iterrows():
        print(f"  {row['rank']}. {row['name']:55s}  sim={row['similarity']:.3f}")
        print(f"     {row['explanation']}")


if __name__ == "__main__":
    main()
