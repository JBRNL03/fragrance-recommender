"""
app.py
------
Streamlit demo for the fragrance recommender. Two tabs:

    1. Find similar to a fragrance I love
       — pick from a dropdown, get top-k similar fragrances + explanations.

    2. Build my scent profile
       — multi-select notes/accords/season/gender for a cold-start query.

Run with:
    streamlit run app/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Make src/ importable regardless of where streamlit is launched from.
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from recommender import Recommender  # noqa: E402


st.set_page_config(
    page_title="Personalized Fragrance Recommender",
    page_icon="🧴",
    layout="centered",
)


@st.cache_resource
def load_recommender() -> Recommender:
    return Recommender.load(
        parquet=str(REPO_ROOT / "data/processed/fragrances.parquet"),
        matrix=str(REPO_ROOT / "data/processed/feature_matrix.npz"),
        meta=str(REPO_ROOT / "data/processed/feature_meta.json"),
    )


def render_results(df) -> None:
    for _, row in df.iterrows():
        st.markdown(f"**{row['name']}** — similarity {row['similarity']:.3f}")
        st.caption(f"Accords: {row['accords']}")
        st.caption(row["explanation"])
        st.divider()


def main() -> None:
    st.title("🧴 Personalized Fragrance Recommender")
    st.caption("CS4210 Applied Project — James Bernal")

    try:
        rec = load_recommender()
    except FileNotFoundError:
        st.error(
            "Processed data not found. From the repo root, run:\n\n"
            "```\n"
            "python src/build_dataset.py\n"
            "python src/preprocess.py\n"
            "python src/features.py\n"
            "```\n"
            "then refresh this page."
        )
        return

    tab1, tab2 = st.tabs([
        "Find similar to a fragrance I love",
        "Build my scent profile",
    ])

    # ---------------- Tab 1 ----------------
    with tab1:
        names = rec.list_names()
        choice = st.selectbox("Pick a fragrance you already love:", names)
        k = st.slider("How many recommendations?", min_value=3, max_value=10, value=5)
        if st.button("Find similar fragrances", type="primary"):
            try:
                out = rec.recommend_by_fragrance(choice, k=k)
            except KeyError as e:
                st.error(str(e))
                return
            render_results(out)

    # ---------------- Tab 2 ----------------
    with tab2:
        st.write("Describe your ideal scent. Anything you leave blank is ignored.")
        meta = rec.meta
        top = st.multiselect("Top notes",    meta.note_vocab)
        mid = st.multiselect("Middle notes", meta.note_vocab)
        base = st.multiselect("Base notes",  meta.note_vocab)
        accords = st.multiselect("Accords",  meta.accord_vocab)
        col1, col2 = st.columns(2)
        with col1:
            season = st.selectbox("Season", ["(any)"] + meta.seasons)
        with col2:
            gender = st.selectbox("Gender", ["(any)"] + meta.genders)
        k = st.slider("How many recommendations?",
                      min_value=3, max_value=10, value=5, key="profile_k")
        if st.button("Recommend from profile", type="primary"):
            try:
                out = rec.recommend_by_profile(
                    top=top, middle=mid, base=base, accords=accords,
                    season=(None if season == "(any)" else season),
                    gender=(None if gender == "(any)" else gender),
                    k=k,
                )
            except ValueError as e:
                st.error(str(e))
                return
            render_results(out)


if __name__ == "__main__":
    main()
