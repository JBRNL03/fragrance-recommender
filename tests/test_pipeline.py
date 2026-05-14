"""
Smoke + correctness tests. Run with: pytest -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import build_dataset
from preprocess import preprocess, NOTE_ALIASES, _apply_aliases, _split_list
from features import build_features, load_features, build_query_vector
from recommender import Recommender
from evaluate import build_pairs_from_family, evaluate_index


def _tmp_paths(tmp_path: Path) -> dict[str, Path]:
    return {
        "csv":     tmp_path / "raw.csv",
        "parquet": tmp_path / "frag.parquet",
        "matrix":  tmp_path / "X.npz",
        "meta":    tmp_path / "meta.json",
    }


def _setup_data(tmp_path: Path, n_rows: int = 300):
    p = _tmp_paths(tmp_path)
    rows = build_dataset.generate(n_rows=n_rows, seed=7)
    build_dataset.write_csv(rows, p["csv"])
    preprocess(p["csv"], p["parquet"])
    X, meta = build_features(p["parquet"], p["matrix"], p["meta"])
    return p, X, meta


# ---------------------------------------------------------------------------
# build_dataset
# ---------------------------------------------------------------------------

def test_generate_row_count():
    rows = build_dataset.generate(n_rows=50, seed=1)
    assert len(rows) == 50


def test_generate_schema():
    rows = build_dataset.generate(n_rows=10, seed=1)
    required = {"name", "brand", "year", "gender", "top_notes", "middle_notes",
                "base_notes", "accords", "season", "longevity", "sillage", "rating"}
    assert required.issubset(rows[0].keys())


def test_generate_is_deterministic():
    a = build_dataset.generate(n_rows=20, seed=42)
    b = build_dataset.generate(n_rows=20, seed=42)
    assert a == b


# ---------------------------------------------------------------------------
# preprocess
# ---------------------------------------------------------------------------

def test_split_list_basic():
    assert _split_list("a|b|c") == ["a", "b", "c"]
    assert _split_list("") == []
    assert _split_list(None) == []
    assert _split_list("  A | B ") == ["a", "b"]


def test_apply_aliases_collapses_duplicates():
    out = _apply_aliases(["vanille", "vanilla", "agarwood"])
    assert out == ["vanilla", "oud"]


def test_alias_map_covers_known_pairs():
    # The presence of these specific aliases is what the report claims.
    assert NOTE_ALIASES["vanille"] == "vanilla"
    assert NOTE_ALIASES["agarwood"] == "oud"


def test_preprocess_end_to_end(tmp_path: Path):
    p, _, _ = _setup_data(tmp_path, n_rows=100)
    df = pd.read_parquet(p["parquet"])
    assert len(df) > 0
    # No NaNs in imputed numeric columns.
    assert df["longevity"].isna().sum() == 0
    assert df["sillage"].isna().sum() == 0
    # All note lists are Python lists (not raw strings).
    assert isinstance(df.iloc[0]["top_notes"], (list, np.ndarray))


# ---------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------

def test_feature_matrix_shape(tmp_path: Path):
    p, X, meta = _setup_data(tmp_path, n_rows=150)
    df = pd.read_parquet(p["parquet"])
    assert X.shape[0] == len(df)
    assert X.shape[1] == meta.n_features
    # Should be sparse and non-empty.
    assert X.nnz > 0


def test_feature_slices_are_contiguous(tmp_path: Path):
    _, _, meta = _setup_data(tmp_path, n_rows=100)
    # Slices should tile [0, n_features) without overlap.
    intervals = sorted(meta.slices.values())
    assert intervals[0][0] == 0
    for (s1, e1), (s2, e2) in zip(intervals, intervals[1:]):
        assert e1 == s2, f"gap between {s1, e1} and {s2, e2}"


def test_query_vector_lookup(tmp_path: Path):
    _, _, meta = _setup_data(tmp_path, n_rows=100)
    q = build_query_vector(meta, top=["bergamot"], accords=["fresh"])
    assert q.shape == (1, meta.n_features)
    assert q.nnz >= 1


# ---------------------------------------------------------------------------
# recommender
# ---------------------------------------------------------------------------

def test_recommender_returns_k(tmp_path: Path):
    p, _, _ = _setup_data(tmp_path, n_rows=200)
    r = Recommender.load(parquet=p["parquet"], matrix=p["matrix"], meta=p["meta"])
    out = r.recommend_by_fragrance(r.list_names()[0], k=5)
    assert len(out) == 5
    # Cosine similarity in [-1, 1]; for non-negative feature vectors it's in [0, 1].
    assert (out["similarity"] >= 0).all()
    assert (out["similarity"] <= 1).all()


def test_recommender_excludes_query_from_results(tmp_path: Path):
    p, _, _ = _setup_data(tmp_path, n_rows=200)
    r = Recommender.load(parquet=p["parquet"], matrix=p["matrix"], meta=p["meta"])
    query = r.list_names()[0]
    out = r.recommend_by_fragrance(query, k=5)
    assert query not in set(out["name"]), "anchor should not be recommended to itself"


def test_recommender_profile_query(tmp_path: Path):
    p, _, _ = _setup_data(tmp_path, n_rows=200)
    r = Recommender.load(parquet=p["parquet"], matrix=p["matrix"], meta=p["meta"])
    out = r.recommend_by_profile(
        top=["bergamot"], accords=["woody", "amber"], k=5,
    )
    assert len(out) == 5
    assert "explanation" in out.columns


def test_recommender_empty_profile_errors(tmp_path: Path):
    p, _, _ = _setup_data(tmp_path, n_rows=100)
    r = Recommender.load(parquet=p["parquet"], matrix=p["matrix"], meta=p["meta"])
    try:
        r.recommend_by_profile(top=[], accords=[], k=5)
    except ValueError:
        return
    raise AssertionError("empty profile should raise ValueError")


# ---------------------------------------------------------------------------
# evaluate
# ---------------------------------------------------------------------------

def test_evaluation_runs_and_main_beats_baseline(tmp_path: Path):
    p, X, meta = _setup_data(tmp_path, n_rows=500)
    df = pd.read_parquet(p["parquet"])
    pairs = build_pairs_from_family(df, n_anchors=20, n_positives=5, seed=0)
    assert len(pairs) > 0

    main_metrics = evaluate_index(X, pairs, k=5)

    # Accord-only baseline (zero out everything except accord block).
    from evaluate import build_accord_only_matrix
    X_acc = build_accord_only_matrix(X, meta.slices)
    base_metrics = evaluate_index(X_acc, pairs, k=5)

    assert 0.0 <= main_metrics["precision_at_k"] <= 1.0
    assert main_metrics["mrr"] >= base_metrics["mrr"], (
        "Main model should not lose to accord-only baseline on MRR"
    )
