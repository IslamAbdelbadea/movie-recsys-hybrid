"""Train, tune and evaluate the Streamix hybrid recommender; export serving artifacts.

    python src/train.py --dataset ml-1m --only primary
    python src/train.py --dataset ml-1m --only robustness
    python src/train.py --dataset ml-1m --only export

Each stage is checkpointed, so the stages can run in separate processes.
Protocol: fit every component on train, choose the content weighting / CF component /
blend weights on the validation slice only, then score the test slice once.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from scipy import sparse

import data as D
import evaluate as E
from models import ContentModel, ImplicitALS, ItemKNN, popularity_scores

GRID = [(a, b, c) for a in (0, .25, .5, .75, 1.) for b in (0, .25, .5, .75, 1.)
        for c in (0, .25, .5, .75, 1.) if a + b + c > 0]


def build_matrix(df, uidx, iidx, shape):
    return sparse.csr_matrix((df.rating.values.astype(np.float32),
                              (df.userId.map(uidx).values, df.movieId.map(iidx).values)),
                             shape=shape)


def run_split(name, split_fn, ratings, V, uidx, iidx, shape, als_k, als_iters):
    t_start = time.time()
    train, val, test = split_fn(ratings)
    for df in (train, val, test):
        df["u"] = df.userId.map(uidx); df["i"] = df.movieId.map(iidx)
    R_tr = build_matrix(train, uidx, iidx, shape)
    seen = (R_tr > 0).toarray()
    rel_val, rel_test = E.to_relevance(val), E.to_relevance(test)
    seen_tv = seen.copy()
    seen_tv[val.u.values, val.i.values] = True
    cnt = np.asarray((R_tr > 0).sum(0)).ravel()
    cold_items = set(np.where(cnt <= 5)[0].tolist())
    rel_cold = {u: np.array([i for i in items if i in cold_items])
                for u, items in rel_test.items()}
    rel_cold = {u: v for u, v in rel_cold.items() if len(v)}
    print(f"\n=== {name}: train {len(train)}  val {len(val)}  test {len(test)}"
          f"  | cold test items (<=5 train ratings): {len(rel_cold)} users", flush=True)

    timings = {}
    t0 = time.time(); pop = popularity_scores(R_tr)
    pop_scores = np.tile(pop, (shape[0], 1)); timings["popularity"] = round(time.time() - t0, 1)

    def report(tag, scores):
        m_val = E.evaluate(scores, seen, rel_val)
        m_test = E.evaluate(scores, seen_tv, rel_test)
        m_cold = E.evaluate(scores, seen_tv, rel_cold)
        m_test["coverage"] = E.coverage(scores, seen_tv)
        print("  %-12s val NDCG %.4f | TEST P %.4f R %.4f N %.4f cov %.3f | cold-only R %.4f"
              % (tag, m_val["ndcg@10"], m_test["precision@10"], m_test["recall@10"],
                 m_test["ndcg@10"], m_test["coverage"], m_cold["recall@10"]), flush=True)
        return {"val": m_val, "test": m_test, "cold_test": m_cold}

    rows = {"MostPopular": report("MostPopular", pop_scores)}

    # ---- content: three profile weightings, keep the best on validation
    t0 = time.time()
    cm = ContentModel(V)
    cont_scores, cont_rows, best_cm = {}, {}, None
    for mode in ("rating", "centred", "binary"):
        S = cm.score_all(R_tr, mode)
        cont_rows[mode] = report(f"content[{mode}]", S)
        cont_scores[mode] = S
        if best_cm is None or cont_rows[mode]["val"]["ndcg@10"] > cont_rows[best_cm]["val"]["ndcg@10"]:
            best_cm = mode
        if mode != best_cm:
            del cont_scores[mode]
    cont_best = cont_scores[best_cm]
    for k_ in list(cont_scores):
        if k_ != best_cm:
            del cont_scores[k_]
    timings["content"] = round(time.time() - t0, 1)
    rows["ContentOnly"] = cont_rows[best_cm]

    # ---- item-item CF
    t0 = time.time()
    knn = ItemKNN(100).fit(R_tr)
    knn_scores = knn.score_all()
    rows["ItemKNN-CF"] = report("ItemKNN-CF", knn_scores)
    timings["item_knn"] = round(time.time() - t0, 1)

    # ---- implicit ALS
    t0 = time.time()
    als = ImplicitALS(factors=als_k, alpha=15.0, reg=0.1, iters=als_iters).fit(R_tr)
    als_scores = als.score_all()
    rows["ALS-CF"] = report("ALS-CF", als_scores)
    timings["als"] = round(time.time() - t0, 1)

    best_cf = "ALS-CF" if rows["ALS-CF"]["val"]["ndcg@10"] >= rows["ItemKNN-CF"]["val"]["ndcg@10"] else "ItemKNN-CF"
    cf_scores = als_scores if best_cf == "ALS-CF" else knn_scores
    del als_scores, knn_scores, knn
    print(f"  -> chosen on val: content weighting = {best_cm}, CF = {best_cf}", flush=True)

    # ---- blend: rank-normalise once, tune the three weights on validation
    parts = {"cf": E.rank_normalise(cf_scores, seen),
             "cont": E.rank_normalise(cont_best, seen),
             "pop": E.rank_normalise(pop_scores, seen)}
    del cf_scores, cont_best, pop_scores
    best = None
    for a, b, c in GRID:
        w = np.array([a, b, c]) / (a + b + c)
        S = w[0] * parts["cf"] + w[1] * parts["cont"] + w[2] * parts["pop"]
        m = E.evaluate(S, seen, rel_val)
        if best is None or m["ndcg@10"] > best[1]["ndcg@10"]:
            best = ((a, b, c), m)
        del S
    (a, b, c), val_hybrid = best
    w = np.array([a, b, c]) / (a + b + c)
    print("  -> blend weights cf/content/pop = %s  val NDCG %.4f"
          % (tuple(np.round(w, 3)), val_hybrid["ndcg@10"]), flush=True)
    hybrid = w[0] * parts["cf"] + w[1] * parts["cont"] + w[2] * parts["pop"]
    rows["HYBRID"] = report("HYBRID", hybrid)
    rows["HYBRID"]["val"] = val_hybrid

    return {"split": name, "n_train": len(train), "n_val": len(val), "n_test": len(test),
            "n_cold_test_users": len(rel_cold),
            "content_weighting": best_cm, "cf_component": best_cf,
            "weights": {"cf": round(float(w[0]), 4), "content": round(float(w[1]), 4),
                        "pop": round(float(w[2]), 4)},
            "rows": rows, "timings_s": timings, "total_s": round(time.time() - t_start, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ml-1m")
    ap.add_argument("--only", default="all", choices=["all", "primary", "robustness", "export"])
    ap.add_argument("--als-k", type=int, default=64)
    ap.add_argument("--als-iters", type=int, default=12)
    ap.add_argument("--lsa", type=int, default=192)
    ap.add_argument("--out", default="artifacts")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tag = args.dataset.replace("-", "_")

    ds = D.load_movielens(args.dataset)
    cat = D.build_content_text(ds.catalog, D.load_tmdb())
    X, vec = D.build_tfidf(cat.content_text)
    V, svd = D.build_lsa(X, args.lsa)
    users = np.sort(ds.ratings.userId.unique()); items = cat.movieId.values
    uidx = {u: i for i, u in enumerate(users)}; iidx = {m: i for i, m in enumerate(items)}
    shape = (len(users), len(items))
    print(f"{args.dataset}: {len(ds.ratings)} ratings | {shape[0]} users | {shape[1]} items "
          f"| tf-idf {X.shape} | LSA {V.shape} "
          f"| TMDb metadata on {cat.has_tmdb.mean()*100:.1f}% of items, "
          f"{ds.ratings.movieId.map(cat.set_index('movieId').has_tmdb).mean()*100:.1f}% of ratings", flush=True)

    stages = {"primary": ("leave-last-out (temporal)", E.leave_last_out),
              "robustness": ("per-user temporal 80/20", E.temporal_80_20)}
    todo = stages.items() if args.only == "all" else \
        [(k, v) for k, v in stages.items() if k == args.only]
    for key, (name, fn) in todo:
        fp = f"{args.out}/results_{tag}_{key}.json"
        if os.path.exists(fp):
            print("skip (checkpoint exists):", fp); continue
        res = run_split(name, fn, ds.ratings, V, uidx, iidx, shape, args.als_k, args.als_iters)
        json.dump(res, open(fp, "w"), indent=1)
        print("wrote", fp, flush=True)

    if args.only in ("all", "export") and not os.path.exists(f"{args.out}/model.json"):
        print("\n=== export model (fit on every rating)", flush=True)
        R_all = build_matrix(ds.ratings, uidx, iidx, shape)
        pop = popularity_scores(R_all)
        cm = ContentModel(V)
        als = ImplicitALS(factors=args.als_k, alpha=15.0, reg=0.1, iters=args.als_iters).fit(R_all)
        knn = ItemKNN(50).fit(R_all)
        np.save(f"{args.out}/content_vectors.npy", V)
        np.save(f"{args.out}/als_item_factors.npy", als.item_factors)
        np.save(f"{args.out}/als_user_factors.npy", als.user_factors)
        np.savez_compressed(f"{args.out}/item_neighbours.npz",
                            idx=knn.S.indices.reshape(knn.S.shape[0], -1),
                            sim=knn.S.data.reshape(knn.S.shape[0], -1).astype(np.float32))
        out = cat[["movieId", "title", "year", "genres", "tmdbId", "has_tmdb"]].copy()
        out["n_ratings"] = out.movieId.map(ds.ratings.groupby("movieId").size()).fillna(0).astype(int)
        out["mean_rating"] = out.movieId.map(ds.ratings.groupby("movieId").rating.mean()).round(3)
        out["popularity"] = pop
        out.to_csv(f"{args.out}/items.csv", index=False)
        pd.DataFrame({"userId": users, "index": np.arange(len(users))}).to_csv(
            f"{args.out}/users.csv", index=False)
        best = None
        for key in stages:
            fp = f"{args.out}/results_{tag}_{key}.json"
            if os.path.exists(fp):
                r = json.load(open(fp))
                if best is None:
                    best = r
        meta = {"dataset": args.dataset, "n_users": int(shape[0]), "n_items": int(shape[1]),
                "n_ratings": int(len(ds.ratings)),
                "sparsity_pct": round(100 * len(ds.ratings) / (shape[0] * shape[1]), 2),
                "tfidf_vocab": int(X.shape[1]), "lsa_dim": int(V.shape[1]),
                "tmdb_item_coverage_pct": round(float(cat.has_tmdb.mean() * 100), 1),
                "tmdb_rating_coverage_pct": round(float(
                    ds.ratings.movieId.map(cat.set_index("movieId").has_tmdb).mean() * 100), 1),
                "als": {"factors": args.als_k, "alpha": 15.0, "reg": 0.1, "iters": args.als_iters},
                "blend": {"cf": best["weights"]["cf"], "content": best["weights"]["content"],
                          "pop": best["weights"]["pop"],
                          "cf_component": best["cf_component"],
                          "content_weighting": best["content_weighting"]},
                "n_items_catalog": int(shape[1])}
        json.dump(meta, open(f"{args.out}/model.json", "w"), indent=1)
        print("wrote", f"{args.out}/model.json", flush=True)


if __name__ == "__main__":
    main()
