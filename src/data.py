"""Dataset loading and content features for the Streamix recommender."""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

DATA_DIR = "data"


# --------------------------------------------------------------------------- #
# MovieLens
# --------------------------------------------------------------------------- #
@dataclass
class Dataset:
    ratings: pd.DataFrame          # userId, movieId, rating, timestamp
    catalog: pd.DataFrame          # movieId, title, year, genres, tmdbId, ...
    name: str


def _norm_title(t: str) -> str:
    t = str(t).lower().replace("&", "and")
    t = re.sub(r"[,:;!\.\'\"\(\)\-]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    m = re.match(r"^(.*), (the|a|an|les|la|le)$", t)
    if m:
        t = f"{m.group(2)} {m.group(1)}"
    return t


def load_movielens(name: str) -> Dataset:
    """name: 'ml-1m' (1M ratings, 6040 users) or 'ml-latest-small' (100k ratings, 610 users)."""
    if name == "ml-1m":
        d = f"{DATA_DIR}/ml-1m"
        ratings = pd.read_csv(f"{d}/ratings.dat", sep="::", engine="python",
                              names=["userId", "movieId", "rating", "timestamp"],
                              encoding="latin-1")
        movies = pd.read_csv(f"{d}/movies.dat", sep="::", engine="python",
                             names=["movieId", "title", "genres"], encoding="latin-1")
        tags = None
    elif name == "ml-latest-small":
        d = f"{DATA_DIR}/ml-latest-small"
        ratings = pd.read_csv(f"{d}/ratings.csv")
        movies = pd.read_csv(f"{d}/movies.csv")
        tags = pd.read_csv(f"{d}/tags.csv")
    else:
        raise ValueError(name)

    # keep only movies that have at least one rating -> the recommendable catalog
    keep = ratings.movieId.value_counts().index
    movies = movies[movies.movieId.isin(keep)].copy()
    movies["year"] = movies.title.str.extract(r"\((\d{4})\)\s*$")[0]

    # TMDb id: exact join through MovieLens links.csv (the two datasets share movieId space)
    links = pd.read_csv(f"{DATA_DIR}/ml-latest-small/links.csv")
    movies = movies.merge(links[["movieId", "tmdbId"]], on="movieId", how="left")

    if tags is not None:
        tg = (tags.assign(tag=tags.tag.str.lower().str.strip().str.replace(r"\s+", "_", regex=True))
                  .groupby("movieId").tag.apply(lambda s: sorted(set(s))).rename("ml_tags"))
        movies = movies.merge(tg, on="movieId", how="left")

    movies = movies.sort_values("movieId").reset_index(drop=True)
    return Dataset(ratings=ratings, catalog=movies, name=name)


# --------------------------------------------------------------------------- #
# TMDb metadata (the TMDB 5000 dataset: keywords, cast, crew, overview)
# --------------------------------------------------------------------------- #
def load_tmdb(path: str = f"{DATA_DIR}/tmdb_5000_movies.csv",
              credits_path: str = f"{DATA_DIR}/tmdb_5000_credits.csv") -> pd.DataFrame:
    def names(s):
        try:
            return [d["name"] for d in ast.literal_eval(s)]
        except Exception:
            return []

    def top_cast(s, n=5):
        try:
            c = sorted(ast.literal_eval(s), key=lambda d: d.get("order", 99))[:n]
            return [d["name"] for d in c]
        except Exception:
            return []

    def directors(s):
        try:
            return [d["name"] for d in ast.literal_eval(s) if d.get("job") == "Director"]
        except Exception:
            return []

    tm = pd.read_csv(path)
    cr = pd.read_csv(credits_path, usecols=["movie_id", "cast", "crew"])
    tm["keywords"] = tm.keywords.map(names)
    tm["genres_tmdb"] = tm.genres.map(names)
    cr["cast5"] = cr.cast.map(top_cast)
    cr["directors"] = cr.crew.map(directors)
    tm = tm.merge(cr[["movie_id", "cast5", "directors"]], left_on="id", right_on="movie_id", how="left")
    tm["overview"] = tm.overview.fillna("")
    return tm[["id", "keywords", "genres_tmdb", "cast5", "directors", "overview", "vote_average"]]


# --------------------------------------------------------------------------- #
# Content text + TF-IDF / LSA
# --------------------------------------------------------------------------- #
def build_content_text(catalog: pd.DataFrame, tmdb: pd.DataFrame) -> pd.DataFrame:
    """One text 'soup' per movie from genres, keywords, cast, director, overview, tags, decade."""
    cat = catalog.merge(tmdb, left_on="tmdbId", right_on="id", how="left")

    def soup(row):
        parts = []
        genres = row.genres.split("|") if isinstance(row.genres, str) else []
        genres = [g.lower().replace(" ", "_") for g in genres if g != "(no genres listed)"]
        parts += genres * 3                                   # genres weigh most
        if isinstance(row.genres_tmdb, list):
            parts += [g.lower().replace(" ", "_") for g in row.genres_tmdb]
        if isinstance(row.keywords, list):
            parts += [k.lower().replace(" ", "_") for k in row.keywords]
        if isinstance(row.cast5, list):
            parts += [c.lower().replace(" ", "_") for c in row.cast5]
        if isinstance(row.directors, list):
            parts += [d.lower().replace(" ", "_") for d in row.directors] * 2
        if isinstance(row.get("ml_tags"), list):
            parts += list(row.ml_tags)
        if isinstance(row.overview, str) and row.overview:
            parts.append(re.sub(r"[^a-zA-Z0-9 ]", " ", row.overview.lower()))
        if row.year == row.year:
            parts.append(f"decade_{int(row.year)//10*10}")
        return " ".join(parts)

    cat["content_text"] = cat.apply(soup, axis=1)
    cat["has_tmdb"] = cat.id.notna()
    return cat


def build_tfidf(text: pd.Series, min_df: int = 2, max_features: int = 20000):
    vec = TfidfVectorizer(sublinear_tf=True, min_df=min_df, max_features=max_features,
                          stop_words="english", token_pattern=r"(?u)\b[a-z0-9_]{2,}\b")
    X = normalize(vec.fit_transform(text))
    return X, vec


def build_lsa(X: sparse.csr_matrix, n_components: int = 192, seed: int = 42):
    svd = TruncatedSVD(n_components=n_components, random_state=seed, n_iter=6)
    Z = svd.fit_transform(X)
    Z = Z - Z.mean(axis=0, keepdims=True)          # centre: removes the "generic movie" direction
    Z = normalize(Z).astype(np.float32)
    return Z, svd
