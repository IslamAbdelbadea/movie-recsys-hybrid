"""Streamix demo: pick a few movies you like, get a top-10 with a reason per row.

Same inference path as the offline evaluation: an implicit-ALS fold-in builds a
vector for the visitor from the movies they picked, content vectors cover movies
with few ratings, and the two are rank-blended into a top-10.
"""
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from streamix_demo import StreamixDemo  # noqa: E402

ART = HERE  # model.json, items.csv and the two .npy files sit next to this file


@st.cache_resource(show_spinner="Loading the model (once)…")
def load_model() -> StreamixDemo:
    return StreamixDemo(str(ART))


@st.cache_data(show_spinner=False)
def movie_table() -> pd.DataFrame:
    m = load_model()
    return pd.DataFrame(
        {
            "movieId": m.items.movieId.values,
            "title": m.titles,
            "genres": m.items.genres.fillna("").values,
            "n_ratings": m.items.n_ratings.values,
        }
    )


st.set_page_config(page_title="Streamix recommender demo", page_icon="🎬", layout="wide")

st.title("Movie recommender demo")
st.write(
    "Pick 5–10 movies you like. The model folds your picks into a taste vector "
    "(implicit ALS over MovieLens 32M) and blends it with content similarity for "
    "movies that have few ratings. Every recommendation comes with the reason it surfaced."
)

movies = movie_table()
model = load_model()

query = st.text_input(
    "Search the catalogue",
    placeholder="e.g. matrix, godfather, toy story, parasite",
    help="84,432 movies. Type part of a title; the 60 most-rated matches are offered below.",
)

if query.strip():
    mask = movies["title"].str.contains(query.strip(), case=False, regex=False, na=False)
    candidates = movies.loc[mask].nlargest(60, "n_ratings")["title"].tolist()
else:
    candidates = movies.nlargest(60, "n_ratings")["title"].tolist()

selected = st.multiselect(
    "Movies you like",
    options=sorted(set(candidates) | set(st.session_state.get("picked", []))),
    key="picked",
    placeholder="Choose 5–10 movies",
)

ratings = {}
if selected:
    with st.expander("Rate each one (optional, 4 = liked a lot)", expanded=False):
        for title in selected:
            ratings[title] = st.slider(title, 1.0, 5.0, 4.0, 0.5, key=f"rating::{title}")

if not selected:
    st.info("Pick at least one movie to see recommendations.")
    st.stop()

if len(selected) > 10:
    st.warning("Ten is plenty — the model works best with 5–10. Using the first 10.")
    selected = selected[:10]

id_by_title = dict(zip(movies["title"], movies["movieId"]))
history = [(int(id_by_title[t]), float(ratings.get(t, 4.0))) for t in selected]

with st.spinner("Scoring the catalogue…"):
    out = model.recommend(history, k=10)

st.subheader("Top 10 for you")

show = pd.DataFrame(
    {
        "#": range(1, len(out) + 1),
        "Movie": out["title"].values,
        "Genres": out["genres"].fillna("").str.replace("|", ", ", regex=False).values,
        "Ratings": out["n_ratings"].values,
        "Why": out["reason"].values,
    }
)
st.dataframe(
    show,
    hide_index=True,
    width="stretch",
    column_config={
        "#": st.column_config.NumberColumn(width="small"),
        "Movie": st.column_config.TextColumn(width="medium"),
        "Genres": st.column_config.TextColumn(width="small"),
        "Ratings": st.column_config.NumberColumn(
            help="How many MovieLens ratings this movie has. Low numbers mean the content signal decides.",
            format="%d",
            width="small",
        ),
        "Why": st.column_config.TextColumn(width="large"),
    },
)

with st.expander("What this model is", expanded=False):
    st.markdown(
        "- **Implicit ALS** over MovieLens 32M (84,432 movies): taste learned from who rated what, "
        "with an item-confidence term of `n_ratings / (n_ratings + 10)`.\n"
        "- **Your vector** comes from one least-squares fold-in over the movies you picked, weighted by your ratings.\n"
        "- **Content fallback** (TF-IDF → LSA, 128 dims): for movies with few ratings the content similarity takes over.\n"
        "- **Reasons** come from the same sum that produced the score: the picked movie that contributed most "
        "to that row, capped at twice per list so the reasons are not all the same sentence."
    )

st.caption(
    "Measured offline on MovieLens 32M, leave-last-out: recall@10 **0.0624** for the final model "
    "(CF-ALS alone: 0.0604) vs **0.0456** for most-popular. That is ranking quality over the "
    "84,432-movie catalogue, not a speed figure. This demo's own top-10 request, one CPU, "
    "in-process: **p50 14 ms** (ALS fold-in for a new visitor + full-catalogue scoring). The HTTP "
    "endpoint measures p50 8.02 ms and bare FAISS retrieval p50 3.47 ms because neither pays for "
    "the fold-in. Every number is labelled in the README."
)
st.caption(
    "Data: MovieLens 32M, GroupLens Research (not redistributed; derived artifacts only). "
    "Content features use metadata from the TMDB 5000 dataset. "
    "This product uses the TMDB API but is not endorsed or certified by TMDB."
)
