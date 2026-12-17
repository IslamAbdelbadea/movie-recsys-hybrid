"""Latency of a top-10 request, measured on the exported model."""
import json
import time

import numpy as np
import pandas as pd

import data as D
from recommender import StreamixRecommender

rec = StreamixRecommender("artifacts")
ds = D.load_movielens(rec.meta["dataset"])
last = ds.ratings.sort_values(["userId", "timestamp"]).groupby("userId").tail(20)
hist = last.groupby("userId").apply(lambda g: list(zip(g.movieId.values, g.rating.values)))
rng = np.random.default_rng(0)
sample = [hist[u] for u in rng.choice(len(hist), size=min(300, len(hist)), replace=False)]

rec.recommend(sample[0], k=10)                     # warm-up
times = []
for h in sample:
    t = time.perf_counter()
    rec.recommend(h, k=10)
    times.append((time.perf_counter() - t) * 1000)
times = np.array(times)
res = {"requests": len(times), "median_ms": round(float(np.median(times)), 2),
       "p95_ms": round(float(np.percentile(times, 95)), 2),
       "mean_ms": round(float(times.mean()), 2),
       "max_ms": round(float(times.max()), 2),
       "history_items_per_request": int(np.median([len(h) for h in sample])),
       "catalog_items": int(len(rec.movie_ids))}
print(json.dumps(res, indent=1))
json.dump(res, open("artifacts/latency.json", "w"), indent=1)
