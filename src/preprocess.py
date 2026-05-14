"""
preprocess.py
-------------
Loads the raw CSV, tokenizes pipe-delimited note/accord lists, normalizes
near-duplicate spellings via a manual alias map, and imputes missing
longevity / sillage with brand-level mean (global mean as fallback).

Writes data/processed/fragrances.parquet so the rest of the pipeline can
read a clean, typed snapshot without re-doing this work.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Alias map — collapses near-duplicate spellings into canonical forms.
# Without this the same scent would be treated as multiple distinct features
# (e.g. "vanille" vs "vanilla"), which destroys cosine similarity quality.
# ---------------------------------------------------------------------------

NOTE_ALIASES = {
    # English spelling variants
    "vanille":    "vanilla",
    "agarwood":   "oud",
    "pachouli":   "patchouli",
    "rosa":       "rose",
    # French → English (Fragrantica mixes languages a lot)
    "tabac":      "tobacco",
    "cuir":       "leather",
    "musc":       "musk",
    "ambre":      "amber",
    "santal":     "sandalwood",
    "cedre":      "cedar",
    "bergamote":  "bergamot",
    "néroli":     "neroli",
    "neroli":     "neroli",
    "vétiver":    "vetiver",
    "vetiver":    "vetiver",
    "lavande":    "lavender",
    "jasmin":     "jasmine",
    "encens":     "incense",
    # Common alternative tag spellings
    "white musk": "musk",
    "ylang-ylang":"ylang ylang",
    "ylang":      "ylang ylang",
    "marine":     "marine notes",
    "ozonic":     "ozonic notes",
}

LIST_COLUMNS = ["top_notes", "middle_notes", "base_notes", "accords"]


def _split_list(cell: object) -> list[str]:
    """Split a pipe-delimited cell into a trimmed list, dropping empties."""
    if pd.isna(cell) or cell == "":
        return []
    return [tok.strip().lower() for tok in str(cell).split("|") if tok.strip()]


def _apply_aliases(tokens: list[str]) -> list[str]:
    """Map each token through the alias dict, dropping duplicates produced
    by collapsing (e.g. ['vanille', 'vanilla'] → ['vanilla'])."""
    seen: set[str] = set()
    out: list[str] = []
    for t in tokens:
        canonical = NOTE_ALIASES.get(t, t)
        if canonical not in seen:
            seen.add(canonical)
            out.append(canonical)
    return out


def _impute_brand_mean(df: pd.DataFrame, col: str) -> pd.Series:
    """Fill NaNs in `col` with the per-brand mean; fall back to global mean
    if a brand has no observations at all."""
    s = pd.to_numeric(df[col], errors="coerce")
    brand_means = s.groupby(df["brand"]).transform("mean")
    global_mean = s.mean()
    return s.fillna(brand_means).fillna(global_mean)


def preprocess(raw_csv: str | Path,
               out_path: str | Path = "data/processed/fragrances.parquet") -> pd.DataFrame:
    raw_csv = Path(raw_csv)
    out_path = Path(out_path)

    df = pd.read_csv(raw_csv)

    # Tokenize + alias-normalize each list column.
    for col in LIST_COLUMNS:
        df[col] = df[col].apply(_split_list).apply(_apply_aliases)

    # Lowercase the simple categorical columns.
    df["gender"] = df["gender"].str.lower().str.strip()
    df["season"] = df["season"].str.lower().str.strip()

    # Impute longevity / sillage.
    df["longevity"] = _impute_brand_mean(df, "longevity")
    df["sillage"]   = _impute_brand_mean(df, "sillage")

    # Coerce numerics.
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["year"]   = pd.to_numeric(df["year"], errors="coerce").astype("Int64")

    # Drop any row that has zero notes AND zero accords — there's nothing to
    # build a feature vector from. (In practice this drops 0 rows on the
    # synthetic data; on real data it might drop a handful.)
    has_signal = df[LIST_COLUMNS].apply(lambda r: any(len(x) for x in r), axis=1)
    dropped = (~has_signal).sum()
    df = df[has_signal].reset_index(drop=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)

    print(f"Preprocessed {len(df)} rows → {out_path}")
    if dropped:
        print(f"  dropped {dropped} rows with no notes/accords")
    avg_notes = df[["top_notes", "middle_notes", "base_notes"]] \
        .apply(lambda r: sum(len(x) for x in r), axis=1).mean()
    avg_accords = df["accords"].apply(len).mean()
    print(f"  avg notes per fragrance:  {avg_notes:.1f}")
    print(f"  avg accords per fragrance: {avg_accords:.1f}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess raw fragrance CSV.")
    parser.add_argument("--raw", type=str, default="data/raw/fragrances.csv")
    parser.add_argument("--out", type=str, default="data/processed/fragrances.parquet")
    args = parser.parse_args()
    preprocess(args.raw, args.out)


if __name__ == "__main__":
    main()
