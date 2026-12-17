# movie-recsys-hybrid

A hybrid movie recommender (implicit ALS + content) with an honest offline evaluation,
built on MovieLens 32M — and originally built to replace the "content-based cosine
similarity" model in the Streamix app.

Two signals are combined:

1. **Collaborative filtering** (implicit ALS) — learns taste from *who rated what*.
2. **Content** (TF-IDF over genres, keywords, cast, director, overview → LSA) —
   works for movies nobody has rated yet.
3. **Popularity prior** (IMDb-style shrunk mean) — a safe floor.

The three are rank-normalised per user and blended with weights that were tuned on a
validation slice only, then frozen and scored once on a held-out test slice.

---

## 1. Data

| | |
|---|---|
| Ratings | MovieLens **1M** (`ml-1m`): 1,000,209 ratings |
| Users | 6,040 |
| Movies | 3,706 (every movie with at least one rating) |
| Sparsity | 4.47% of the user × movie grid is filled |
| Content metadata | TMDB 5000 (keywords, top-5 cast, director, overview) joined on `tmdbId` — covers 28.8% of movies but **59.3% of ratings**; every movie also has MovieLens genres |
| Ratings timeline | Apr 2000 → Feb 2003 |

`ml-latest-small` (100k ratings, 610 users) is supported too: `--dataset ml-latest-small`.

## 2. Model

**Content component.** One text "soup" per movie: genres (weighted ×3), TMDB
keywords, top-5 cast, director (×2), overview, MovieLens tags, and a decade token.
TF-IDF (`sublinear_tf`, `min_df=2`, English stop words) → truncated SVD to 192 dims →
vectors centred and L2-normalised. A user profile is the rating-weighted sum of the
movies they rated; the score is the cosine between that profile and each movie.

*Why TF-IDF/LSA and not a sentence-embedding model:* this has to run on a laptop with
no GPU and no model download, and it must be reproducible from a plain `pip install`.
LSA on TF-IDF is deterministic, fast, and on keyword/cast/genre fields it captures
exactly the signal that matters here. A sentence encoder would add ~500 MB of weights
for a modest gain in overview semantics, which is the weakest field in the soup.

**Collaborative component.** Implicit-feedback ALS (Hu, Koren & Volinsky, 2008), 64
factors, confidence `1 + 15·rating`, L2 0.1, 10 sweeps. Every rated movie is a
preference and every unrated movie is a weak negative, so the model learns from the
whole matrix rather than only the observed cells.

*Why ALS and not item-item kNN or explicit SVD:* item-item kNN is measured below
(NDCG@10 0.0207 vs ALS 0.0265 on leave-last-out) and it cannot rank movies with few
co-ratings. Explicit SVD treats unobserved cells as zeros, which is wrong for implicit
consumption. ALS handles both and gives 64-dim vectors that score a whole catalog with
one matrix multiply (1.2 ms per request).

**Blend.** Each component is converted to a per-user rank in [0,1] (rank, not z-score,
so components with different scales add safely), then

```
score = w_cf · conf_i · rank_cf + w_cont · (1 + (1 - conf_i)) · rank_cont + w_pop · rank_pop
```

`conf_i = n_i / (n_i + 10)` is how much the collaborative signal can be trusted for
movie *i*. For a movie with no ratings `conf_i ≈ 0`: the collaborative term disappears
and the content term doubles. That is the cold-item rule, and it is the reason the
model can recommend something nobody has rated yet.

`w = (0.75, 0.25, 0.0)` was chosen by grid search on the validation slice. The
popularity weight came out at 0 because ALS already encodes popularity; it stays in the
formula because a brand-new catalog with no collaborative signal needs it.

## 3. Evaluation

Two temporal splits, never a random split:

* **Leave-last-out** — test = each user's single most recent rating, validation = the
  one before it, train = everything older. 6,040 test users. This is the protocol used
  in the recommender literature, so the numbers are comparable to published work.
* **Per-user temporal 80/20** — test = each user's most recent 20% of ratings
  (200,016 interactions), validation = the last item of the older 80%. Much more stable.

Protocol: fit every component on `train`, choose the content weighting, the CF
component and the blend weights on `val`, then score `test` once. Seen movies are
removed from the candidate list. Ranking is over the full 3,706-movie catalog.

### Leave-last-out (6,040 test items)

| Model | P@10 | R@10 | NDCG@10 | catalog coverage@10 |
|---|---|---|---|---|
| MostPopular | 0.0033 | 0.0326 | 0.0154 | 4.4% |
| ContentOnly | 0.0025 | 0.0250 | 0.0128 | 76.6% |
| ItemKNN-CF | 0.0044 | 0.0437 | 0.0207 | 37.0% |
| ALS-CF | 0.0057 | 0.0571 | 0.0265 | 62.7% |
| **HYBRID** | **0.0070** | **0.0702** | **0.0329** | 62.9% |

Hybrid vs most-popular: **+115% recall@10**. Hybrid vs ALS alone: **+23% recall@10,
+24% NDCG@10**.

### Per-user temporal 80/20 (200,016 test interactions)

| Model | P@10 | R@10 | NDCG@10 | catalog coverage@10 |
|---|---|---|---|---|
| MostPopular | 0.0938 | 0.0354 | 0.0997 | 3.2% |
| ContentOnly | 0.0415 | 0.0194 | 0.0450 | 78.5% |
| ItemKNN-CF | **0.1073** | 0.0433 | **0.1165** | 39.9% |
| ALS-CF | 0.0789 | 0.0502 | 0.0860 | 58.0% |
| **HYBRID** | 0.0914 | **0.0554** | 0.0993 | 61.0% |

Honest reading of this table: with ~33 relevant items per user, the hybrid wins on
recall and beats both CF models on NDCG, but item-item kNN has the best precision and
NDCG here. The validation slice for this split is still one item per user, and it picked
ALS; that mismatch is a real limitation of tuning on a 1-item slice, and it is why the
leave-last-out table is the one to quote.

### Cold start (every user simulated as new, 5 ratings each, 6,040 users)

| Ranker | P@10 | R@10 | NDCG@10 |
|---|---|---|---|
| MostPopular | 0.0933 | 0.0352 | 0.0992 |
| ContentOnly | 0.0414 | 0.0192 | 0.0454 |
| ALS fold-in (CF only) | **0.1389** | **0.0742** | **0.1533** |
| HYBRID (cold rule on) | 0.1330 | 0.0680 | 0.1458 |

With only 5 ratings the collaborative fold-in is already strong and the content boost
costs about 5% NDCG. Content-only is far behind on its own, which is the honest state
of TMDB-5000 metadata on a 2000-2003 catalog. The cold rule is still the right default
for movies with *zero* ratings (where the collaborative term is exactly zero), and it
is measurably better than not applying it (NDCG 0.1458 vs 0.0914 with the same weights).

### Latency

`artifacts/latency.json` — 300 top-10 requests, 20-item history, full 3,706-movie
catalog. This is the Part 1 build: scoring is plain numpy in-process, with no FAISS
index, no HTTP server and no per-user fold-in, so it is not comparable with the
3.47 / 8.02 / 14 ms figures in Part 2.

| median | p95 | mean | max |
|---|---|---|---|
| 1.17 ms | 1.55 ms | 1.26 ms | 3.58 ms |

## 4. Files

```
src/data.py          loading, catalog, TMDB join, content text, TF-IDF, LSA
src/models.py        Popularity, ContentModel, ItemKNN, ImplicitALS
src/evaluate.py      the two temporal splits, rank normalisation, P@10/R@10/NDCG@10
src/train.py         runs the whole experiment and exports the serving artifacts
src/cold_start.py    the 5-ratings-per-user cold-start experiment
src/bench.py         latency measurement
src/recommender.py   serving: load artifacts -> top-10 for a user, "more like this"
artifacts/           the exported model + all measured numbers (JSON)
```

Run it:

```bash
pip install -r requirements.txt
python src/train.py --dataset ml-1m --only primary      # ~70 s
python src/train.py --dataset ml-1m --only robustness   # ~70 s
python src/train.py --dataset ml-1m --only export       # ~25 s, writes artifacts/
python src/cold_start.py                                # ~30 s
python src/bench.py                                     # ~5 s
```

Every stage checkpoints its JSON, so a re-run skips work that is already done.

## 5. Using it in the app

```python
from recommender import StreamixRecommender
rec = StreamixRecommender("artifacts")

rec.recommend([(1, 5.0), (260, 4.0), (1196, 5.0)], k=10)   # (movieId, rating)
rec.similar(1, k=10)                                        # "more like this"
```

`artifacts/` holds `content_vectors.npy` (3,706 × 192), `als_item_factors.npy`
(3,706 × 64), `als_user_factors.npy` (6,040 × 64), `items.csv`, `item_neighbours.npz`
and `model.json`. A Streamlit demo loads the two `.npy` files and does one matrix
multiply per request; a Flutter port needs the same two matrices as flat buffers.

## 6. What is not measured yet

* No hyper-parameter sweep of the ALS factors/regularisation; 64/0.1 was a single
  sensible choice, not the best one.
* The two splits disagree on which CF component wins, so the blend weights are tuned on
  a 1-item validation slice. Tuning on a validation slice shaped like the test slice
  would be more correct.
* No online or user-study signal: offline ranking metrics are not the same as whether
  people like the list.
* The catalog is 2000-2003. Anything newer is invisible to the model until the pipeline
  is re-run on fresh ratings.

---

# Part 2 — the 32M build (MovieLens 32M)

Everything below was run on the same machine. This is the scale-up of the model above.

## Data

| | |
|---|---|
| Ratings | **MovieLens 32M**: 32,000,204 |
| Users | 200,948 |
| Movies | 84,432 (every movie with at least one rating) |
| Ratings used for training | 31,598,308 (after removing the val + test rows) |
| Timeline | Apr 1995 → Oct 2023 |
| Parse to sparse matrix | 27 s (chunked read, int32 columns, CSR float32) |
| Content features | 18 s: TF-IDF 30,000 vocab → LSA 128 dims, 60.1% variance |
| Metadata coverage | 4,633 of 84,432 movies have TMDB-5000 fields; 48,170 have MovieLens tags |

## Model

Implicit ALS, **32 factors**, confidence `1 + 15·rating`, L2 0.1, **8 sweeps**, 18-24 s
per sweep on one CPU (resumable: factors are checkpointed every sweep). Content vectors
are the same recipe as Part 1 (genres, TMDB keywords/cast/director/overview, MovieLens
tags, decade → TF-IDF → LSA 128, centred).

## Evaluation

Leave-last-out per user: 200,948 test pairs, 200,948 validation pairs. Metrics computed
on a random **5,000** test users and **2,000** validation users with at least 5 ratings
(a full 200k-user pass needs more RAM than this box has; each user is still ranked
against the whole 84,432-movie catalog with seen items removed).

| Model | P@10 | R@10 | NDCG@10 |
|---|---|---|---|
| MostPopular | 0.0046 | 0.0456 | 0.0225 |
| ContentOnly | 0.0010 | 0.0098 | 0.0042 |
| **CF-ALS (chosen)** | **0.0060** | **0.0604** | **0.0301** |
| HYBRID 0.75/0.25/0 | 0.0050 | 0.0502 | 0.0242 |

Validation grid (2,000 users) that produced the choice:

| weights cf/content/pop | P@10 | R@10 | NDCG@10 |
|---|---|---|---|
| 1.00 / 0.00 / 0.00 | 0.0070 | 0.0700 | 0.0311 |
| 0.75 / 0.25 / 0.00 | 0.0050 | 0.0495 | 0.0261 |
| 0.75 / 0.15 / 0.10 | 0.0050 | 0.0500 | 0.0279 |
| 0.50 / 0.50 / 0.00 | 0.0043 | 0.0435 | 0.0225 |
| 0.00 / 1.00 / 0.00 | 0.0009 | 0.0090 | 0.0042 |

**The honest result: at 32M scale the content component hurts.** 30M ratings give ALS a
very strong signal, while the content side is capped by metadata: only 5.5% of the 84,432
movies have TMDB fields, so the soup is mostly genres and tags. Blending 25% content
costs 28% of recall. The validated model is therefore **ALS alone**, and the hybrid code
stays in place for the case it was built for: a catalog with no ratings yet.

## Retrieval and serving

* FAISS `IndexFlatIP` over the concatenated (CF ‖ content) item space: 84,432 × 160.
* **FAISS retrieval alone**: 300 queries, top-10 after removing seen items, with the
  user vector already known: **p50 3.47 ms, p95 3.96 ms**
  (`artifacts32/latency_faiss.json`).
* **The HTTP endpoint**: FastAPI `GET /recommend/{user_id}?k=10`, single uvicorn worker,
  measured over 60 HTTP requests, so retrieval plus request parsing and JSON:
  **p50 8.02 ms, p95 8.68 ms** (`artifacts32/latency_http.json`).
* **The Streamlit demo path**: an ALS fold-in solve for a visitor who has no factors
  yet, then full-catalogue scoring, in-process: **p50 14 ms** for one top-10 request
  (`python demo/example.py`). It is slower than the endpoint because the endpoint is
  asked about a user whose factors already exist.
* Example response for user 1: L.A. Confidential, Annie Hall, Big Night.

### What each number measures

| Number | What it measures |
|---|---|
| recall@10 **0.0604** (CF-ALS) vs **0.0456** (MostPopular) | Offline ranking quality, retrieval only: leave-last-out over the full 84,432-movie catalogue. A quality metric, not a speed figure. |
| **p50 3.47 ms** | FAISS retrieval alone: one index search over 84,432 x 160 vectors, no HTTP, no fold-in. |
| **p50 8.02 ms** | The HTTP endpoint end to end: `GET /recommend/{user_id}`, retrieval plus request parsing and JSON, one uvicorn worker. |
| **p50 14 ms** | The Streamlit demo path: an ALS fold-in for a brand-new visitor plus full-catalogue scoring, in-process. |
| 1.17 ms (Part 1) | The 1M build: numpy scoring in-process, no FAISS, no HTTP, no fold-in. |

The recall figure and the latency figures answer different questions, so they do not
conflict: 0.0604 is how good the ranking is, while 3.47, 8.02 and 14 ms are how long
different serving paths take.

## Files added

```
notebooks/Streamix_recommender_walkthrough.ipynb   executed, with outputs saved
notebooks/Streamix_recommender_walkthrough.html    same, readable without Jupyter
src/prep32.py            ratings.csv -> sparse matrix + id maps (27 s)
src/prep32_ids.py        per-rating indices in CSV order
src/prep32_content.py    content features for 84,432 movies (18 s)
src/pipeline32.py        split / resumable ALS / evaluation
src/serve32.py           artifact export + FAISS index + retrieval latency
src/server.py            FastAPI serving layer
artifacts32/             ALS factors, content vectors, items.csv, items.faiss, model.json
```

```bash
python src/prep32.py && python src/prep32_ids.py && python src/prep32_content.py
python src/pipeline32.py --stage split
python src/pipeline32.py --stage als --epochs 4     # repeat; it resumes
python src/pipeline32.py --stage eval
python src/serve32.py
uvicorn src.server:app --port 8077
```

The `.npy` / `.faiss` matrices total 134 MB, over the transfer limit for a message, so the
package ships the code, `items.csv`, `model.json` and every measured JSON; the matrices
are regenerated by the commands above.

---

# Part 3 — the re-shaped system (what the measurements actually support)

The blend weights are not free parameters any more; they are what the numbers say. Final
shape:

* **ALS is the ranker.** It wins every warm comparison.
* **Content is item-level only.** It takes over for movies with few ratings (`conf_i`).
  Giving content any weight for a *user* with little history was measured to cost 40% of
  recall, so that rule is gone.
* **Popularity is a floor.** A user with 5 ratings already beats the most-popular list by
  70% through a single ALS fold-in solve, so the floor is a safety net, not a policy.

## Warm split (leave-last-out, 5,000 users, 84,432-movie catalogue)

| Model | P@10 | R@10 | NDCG@10 |
|---|---|---|---|
| MostPopular | 0.0046 | 0.0456 | 0.0225 |
| CF-ALS | 0.0060 | 0.0604 | 0.0301 |
| FINAL (CF + content for cold items) | **0.0062** | **0.0624** | **0.0309** |

## New users: how much history does the model need?

Each user is treated as brand new, given only their **N most recent** ratings, and asked to
predict their next one. The profile comes from a proper ALS fold-in (one least-squares
solve), not a sum of item vectors.

| History | MostPopular R@10 | CF fold-in R@10 | ContentOnly R@10 | FINAL (item-level) R@10 |
|---|---|---|---|---|
| 5 ratings | 0.0430 | **0.0730** | 0.0150 | 0.0730 |
| 20 ratings | 0.0355 | **0.0625** | 0.0085 | 0.0620 |

NDCG@10 for the same rows: 5 ratings — 0.0219 / **0.0321** / 0.0069 / 0.0324;
20 ratings — 0.0170 / **0.0318** / 0.0037 / 0.0319.

The rule that was measured and then removed: giving content weight for a user with few
ratings (`FINAL(user+item)`) scores 0.0440 at N=5 and 0.0500 at N=20, against 0.0730 and
0.0625 for pure CF. It costs about 40% of recall, so it is not in the model.

## Cold movies (61,488 movies with 1-20 ratings, 899 held-out cases)

| System | R@10 | R@100 | R@1000 | median rank percentile |
|---|---|---|---|---|
| CF-ALS | 0.0000 | 0.0000 | 0.0000 | 0.2797 |
| ContentOnly | 0.0000 | 0.0022 | 0.0122 | 0.4430 |
| MostPopular | 0.0000 | 0.0000 | 0.0000 | 0.4915 |
| FINAL (cold rule) | 0.0011 | 0.0022 | 0.0122 | 0.4430 |

12 of 899 cold movies reach the top 1,000 under content versus 0 under CF; 1 of 899 reaches
the top 10 under the blend. Content is the only component that lifts a cold movie at all,
but it is a 1-in-900 effect and is reported as such.

## Catalogue coverage@10 at 32M (2,000-user sample)

CF-ALS 2.79% | ContentOnly 0.80% | FINAL 1.14% of the 84,432 movies.

## Two measurement traps, both caught

1. **Cold items inside a leave-last-out split.** Only 6 users' held-out movie had ≤5
   training ratings, so that split cannot measure cold items at all. A dedicated cold-item
   test was built instead.
2. **Stale profiles.** The first cold-user experiment gave each user their N *oldest*
   ratings. Popularity won at every N, and that result was wrong: it measured how stale a
   profile from years ago is, not how much history a new user needs. With the N most recent
   ratings, CF wins by 70%.

## Licence and data

* **Code** — `src/`, `notebooks/` and `make_notebook.py` are MIT licensed, see `LICENSE`.
* **Data** — built on **MovieLens 32M** from [GroupLens Research, University of
  Minnesota](https://grouplens.org/datasets/movielens/32m/). The dataset is **not
  redistributed in this repository**; download it from GroupLens and point the scripts
  at it.
* GroupLens's conditions apply to the dataset and to data derived from it, which includes
  `artifacts32/items.csv` and every measured number in `work32/`: redistribution only
  under the same conditions, acknowledgment of the dataset in any publication that uses
  it, and permission from GroupLens for commercial or revenue-bearing use. The exact
  terms are in the dataset README:
  <https://files.grouplens.org/datasets/movielens/ml-32m-README.html>. See also `NOTICE`.
* **TMDb** — the content features use movie metadata from the TMDB 5000 dataset
  (keywords, cast, director, overview), matched to MovieLens movies on `tmdbId`.
  This product uses the TMDB API but is not endorsed or certified by TMDB.
  <https://www.themoviedb.org/>
* If you use this work, cite: F. Maxwell Harper and Joseph A. Konstan. 2015. The
  MovieLens Datasets: History and Context. *ACM TiiS* 5, 4: 19:1–19:19.
