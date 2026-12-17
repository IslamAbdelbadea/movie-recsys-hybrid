"""Content features for ml-32m: 84k movies -> TF-IDF -> LSA, saved to work32/."""
import os, time, json, re, ast
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

OUT = "work32"; t0 = time.time()
if os.path.exists(f"{OUT}/content.npy"):
    print("content.npy exists, skip"); raise SystemExit

D = "data/ml-32m/"
movies = pd.read_csv(D + "movies.csv")
links = pd.read_csv(D + "links.csv")
items = np.load(f"{OUT}/items.npy")
movies = movies[movies.movieId.isin(set(items.tolist()))].merge(links[["movieId", "tmdbId"]], on="movieId", how="left")
movies["year"] = movies.title.str.extract(r"\((\d{4})\)\s*$")[0]

tags = pd.read_csv(D + "tags.csv", usecols=["movieId", "tag"])
tags["tag"] = tags.tag.astype(str).str.lower().str.strip().str.replace(r"\s+", "_", regex=True)
tg = tags.groupby("movieId").tag.apply(lambda s: sorted(set(s))[:40]).rename("ml_tags").reset_index()
movies = movies.merge(tg, on="movieId", how="left")

def names(s):
    try: return [d["name"] for d in ast.literal_eval(s)]
    except Exception: return []
def cast5(s):
    try: return [d["name"] for d in sorted(ast.literal_eval(s), key=lambda d: d.get("order", 99))[:5]]
    except Exception: return []
def dirs(s):
    try: return [d["name"] for d in ast.literal_eval(s) if d.get("job") == "Director"]
    except Exception: return []

tm = pd.read_csv("data/tmdb_5000_movies.csv")
cr = pd.read_csv("data/tmdb_5000_credits.csv", usecols=["movie_id", "cast", "crew"])
tm["kw"] = tm.keywords.map(names); tm["gen"] = tm.genres.map(names)
tm["overview"] = tm.overview.fillna("")
cr["cast5"] = cr.cast.map(cast5); cr["dir"] = cr.crew.map(dirs)
tm = tm.merge(cr[["movie_id", "cast5", "dir"]], left_on="id", right_on="movie_id", how="left")
movies = movies.merge(tm[["id", "kw", "gen", "cast5", "dir", "overview"]], left_on="tmdbId", right_on="id", how="left")
movies["has_tmdb"] = movies.id.notna()
print("items", len(movies), "with TMDB metadata", int(movies.has_tmdb.sum()),
      "with ML tags", int(movies.ml_tags.notna().sum()), f"{time.time()-t0:.0f}s", flush=True)

def soup(row):
    p = []
    g = row.genres.split("|") if isinstance(row.genres, str) else []
    p += [x.lower().replace(" ", "_") for x in g if x != "(no genres listed)"] * 3
    if isinstance(row.gen, list): p += [x.lower().replace(" ", "_") for x in row.gen]
    if isinstance(row.kw, list): p += [x.lower().replace(" ", "_") for x in row.kw]
    if isinstance(row.cast5, list): p += [x.lower().replace(" ", "_") for x in row.cast5]
    if isinstance(row.dir, list): p += [x.lower().replace(" ", "_") for x in row.dir] * 2
    if isinstance(row.ml_tags, list): p += row.ml_tags
    if isinstance(row.overview, str) and row.overview:
        p.append(re.sub(r"[^a-zA-Z0-9 ]", " ", row.overview.lower()))
    if row.year == row.year: p.append(f"decade_{int(row.year)//10*10}")
    return " ".join(p)

movies["content_text"] = movies.apply(soup, axis=1)
movies = movies.sort_values("movieId").reset_index(drop=True)
vec = TfidfVectorizer(sublinear_tf=True, min_df=2, max_features=30000,
                      stop_words="english", token_pattern=r"(?u)\b[a-z0-9_]{2,}\b")
X = normalize(vec.fit_transform(movies.content_text))
print("tfidf", X.shape, "nnz", X.nnz, f"{time.time()-t0:.0f}s", flush=True)
svd = TruncatedSVD(n_components=128, random_state=42, n_iter=5)
Z = svd.fit_transform(X)
Z = Z - Z.mean(0, keepdims=True)
Z = normalize(Z).astype(np.float32)
np.save(f"{OUT}/content.npy", Z)
movies.drop(columns=["content_text"]).to_pickle(f"{OUT}/catalog.pkl")
json.dump({"tfidf_vocab": int(X.shape[1]), "lsa_dim": int(Z.shape[1]),
           "explained_var": round(float(svd.explained_variance_ratio_.sum()), 3),
           "items": int(len(movies)), "tmdb_items": int(movies.has_tmdb.sum()),
           "tagged_items": int(movies.ml_tags.notna().sum()),
           "seconds": round(time.time()-t0, 1)}, open(f"{OUT}/content_meta.json", "w"), indent=1)
print("saved content", Z.shape, f"{time.time()-t0:.0f}s")
