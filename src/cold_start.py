"""Cold-start check: treat every user as brand new with only 5 ratings.

Components are refit on a temporal 80/20 split (train = each user's older 80%). For
each user we keep the 5 most recent TRAIN ratings as their "first 5 ratings ever" and
ask each ranker to predict that user's held-out items. No test interaction is used.
"""
import json

import numpy as np

import data as D
import evaluate as E
from models import ImplicitALS, popularity_scores
from train import build_matrix

N_HIST = 5
ds = D.load_movielens("ml-1m")
cat = D.build_content_text(ds.catalog, D.load_tmdb())
X, _ = D.build_tfidf(cat.content_text)
V, _ = D.build_lsa(X, 192)
users = np.sort(ds.ratings.userId.unique()); items = cat.movieId.values
uidx = {u: i for i, u in enumerate(users)}; iidx = {m: i for i, m in enumerate(items)}
shape = (len(users), len(items))

train, val, test = E.temporal_80_20(ds.ratings)
test["u"] = test.userId.map(uidx); test["i"] = test.movieId.map(iidx)
rel = E.to_relevance(test)

train = train.sort_values(["userId", "timestamp"])
hist = train.groupby("userId").tail(N_HIST)
hist = hist[hist.groupby("userId").userId.transform("size") == N_HIST].copy()
hist["i"] = hist.movieId.map(iidx)
hist_by_u = {uidx[u]: g for u, g in hist.groupby("userId")}

R_tr = build_matrix(train, uidx, iidx, shape)
pop = popularity_scores(R_tr)
als = ImplicitALS(factors=64, alpha=15.0, reg=0.1, iters=10, verbose=False).fit(R_tr)
print("components fitted; users with a 5-rating history:", len(hist_by_u), flush=True)

seen_h = (R_tr > 0).toarray()
for u, g in hist_by_u.items():
    seen_h[u, g.i.values] = True


def profile_scores(factors):
    S = np.zeros(shape, dtype=np.float32)
    for u, g in hist_by_u.items():
        i = g.i.values
        w = g.rating.values.astype(np.float32)
        p = (factors[i] * w[:, None]).sum(0)
        S[u] = factors @ p if p.any() else 0.0
    return S


rk = E.rank_normalise(profile_scores(V), seen_h)
rc = E.rank_normalise(profile_scores(als.item_factors), seen_h)
S_pop = np.tile(pop, (shape[0], 1))
rp = E.rank_normalise(S_pop, seen_h)

b = json.load(open("artifacts/model.json"))["blend"]
w = np.array([b["cf"], b["content"], b["pop"]])
n = np.asarray((R_tr > 0).sum(0)).ravel().astype(np.float32)
conf = n / (n + 10)
S_hybrid = w[0] * conf * rc + w[1] * (1 + (1 - conf)) * rk + w[2] * rp
S_hybrid_noshrink = w[0] * rc + w[1] * (1 + (1 - conf)) * rk + w[2] * rp

rel_sub = {u: rel[u] for u in hist_by_u if u in rel}
out = {"n_users": len(rel_sub), "history_per_user": N_HIST,
       "MostPopular": E.evaluate(S_pop, seen_h, rel_sub),
       "ContentOnly": E.evaluate(rk, seen_h, rel_sub),
       "ALS-foldin": E.evaluate(rc, seen_h, rel_sub),
       "HYBRID-cold": E.evaluate(S_hybrid, seen_h, rel_sub),
       "HYBRID-cold-no-user-shrink": E.evaluate(S_hybrid_noshrink, seen_h, rel_sub)}
for k, v in out.items():
    print(k, v)
json.dump(out, open("artifacts/cold_start.json", "w"), indent=1)
