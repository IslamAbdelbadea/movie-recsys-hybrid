"""ml-32m pipeline: split, resumable implicit ALS, evaluation.

    python src/pipeline32.py --stage split
    python src/pipeline32.py --stage als --epochs 5     # resumable, ~20 s per epoch
    python src/pipeline32.py --stage eval
"""
import argparse, json, os, time
import numpy as np
from scipy import sparse

OUT = "work32"
K, ALPHA, REG = 32, 15.0, 0.1


# ---------------------------------------------------------------- split
def stage_split():
    u = np.load(f"{OUT}/u_idx.npy"); i = np.load(f"{OUT}/i_idx.npy")
    t = np.load(f"{OUT}/timestamps.npy").astype(np.int64)
    n_users = int(np.load(f"{OUT}/users.npy").shape[0])
    live = np.ones(len(t), dtype=bool)

    def newest(mask):
        mx = np.full(n_users, -1, dtype=np.int64)
        np.maximum.at(mx, u[mask], t[mask])
        hit = mask & (t == mx[u])
        idx = np.where(hit)[0]
        _, first = np.unique(u[idx], return_index=True)   # one row per user on ties
        return idx[first]

    t0 = time.time()
    test_pos = newest(live); live[test_pos] = False
    val_pos = newest(live)
    np.save(f"{OUT}/test_pos.npy", test_pos); np.save(f"{OUT}/val_pos.npy", val_pos)
    json.dump({"n_test": int(len(test_pos)), "n_val": int(len(val_pos)),
               "seconds": round(time.time() - t0, 1)},
              open(f"{OUT}/split_meta.json", "w"), indent=1)
    print("test pairs", len(test_pos), "val pairs", len(val_pos), f"{time.time()-t0:.0f}s")


def build_train_matrix():
    """CSR of every rating except the val and test rows."""
    u = np.load(f"{OUT}/u_idx.npy"); i = np.load(f"{OUT}/i_idx.npy")
    r = np.load(f"{OUT}/rating.npy")
    keep = np.ones(len(u), dtype=bool)
    keep[np.load(f"{OUT}/test_pos.npy")] = False
    keep[np.load(f"{OUT}/val_pos.npy")] = False
    users = np.load(f"{OUT}/users.npy"); items = np.load(f"{OUT}/items.npy")
    return sparse.csr_matrix((r[keep], (u[keep], i[keep])), shape=(len(users), len(items)))


# ---------------------------------------------------------------- als
def stage_als(epochs):
    fp = f"{OUT}/als_state.npz"
    R = build_train_matrix().tocsr()
    n_u, n_i = R.shape
    rng = np.random.default_rng(42)
    if os.path.exists(fp):
        st = np.load(fp)
        X, Y, done = st["X"], st["Y"], int(st["epoch"])
        print("resume from epoch", done, flush=True)
    else:
        X = rng.normal(0, 0.01, (n_u, K)); Y = rng.normal(0, 0.01, (n_i, K)); done = 0
    # confidence in place (float32) so we never hold two copies of 32M values
    R.data = 1.0 + ALPHA * R.data.astype(np.float32)
    Rt = R.T.tocsr()
    C, conf, confT = R, R, Rt
    eye = np.eye(K)
    for ep in range(done, done + epochs):
        t0 = time.time()
        YtY = Y.T @ Y + REG * eye
        for uu in range(n_u):
            sl = slice(C.indptr[uu], C.indptr[uu + 1])
            idx = C.indices[sl]
            if len(idx) == 0:
                continue
            cu = conf.data[sl]; Yu = Y[idx]
            X[uu] = np.linalg.solve(YtY + (Yu * (cu - 1.0)[:, None]).T @ Yu,
                                    (Yu * cu[:, None]).sum(0))
        XtX = X.T @ X + REG * eye
        for ii in range(n_i):
            sl = slice(Rt.indptr[ii], Rt.indptr[ii + 1])
            idx = Rt.indices[sl]
            if len(idx) == 0:
                continue
            ci = confT.data[sl]; Xi = X[idx]
            Y[ii] = np.linalg.solve(XtX + (Xi * (ci - 1.0)[:, None]).T @ Xi,
                                    (Xi * ci[:, None]).sum(0))
        np.savez(fp, X=X.astype(np.float32), Y=Y.astype(np.float32), epoch=ep + 1)
        print(f"  epoch {ep+1} done in {time.time()-t0:.0f}s", flush=True)


# ---------------------------------------------------------------- eval
def _rank_rows(S, seen_rows):
    out = np.empty_like(S, dtype=np.float32)
    for r in range(S.shape[0]):
        s = S[r]
        if seen_rows[r] is not None and len(seen_rows[r]):
            s[seen_rows[r]] = -1e9
        order = np.argsort(-s)
        rk = np.empty_like(order)
        rk[order] = np.arange(len(s))
        out[r] = 1.0 - rk / (len(s) - 1)
    return out


def _metrics(S, seen_rows, rel, k=10):
    p = r = n = 0.0
    for row in range(S.shape[0]):
        s = S[row]
        if seen_rows[row] is not None and len(seen_rows[row]):
            s[seen_rows[row]] = -1e9
        top = np.argpartition(-s, k)[:k]
        items = rel.get(row)
        if items is None:
            continue
        hits = [pos for pos, it in enumerate(top.tolist()) if it in items]
        p += len(hits) / k
        r += len(hits) / len(items)
        idcg = sum(1.0 / np.log2(j + 2) for j in range(min(len(items), k)))
        n += (sum(1.0 / np.log2(h + 2) for h in hits) / idcg) if idcg else 0.0
    m = max(len(rel), 1)
    return {"precision@10": round(p / m, 4), "recall@10": round(r / m, 4), "ndcg@10": round(n / m, 4)}


def stage_eval(n_val=2000, n_test=5000, seed=7):
    from models import popularity_scores
    R = build_train_matrix().tocsr()
    st = np.load(f"{OUT}/als_state.npz")
    X, Y = st["X"], st["Y"]
    V = np.load(f"{OUT}/content.npy")
    pop = popularity_scores(R)
    u_all = np.load(f"{OUT}/u_idx.npy"); i_all = np.load(f"{OUT}/i_idx.npy")
    test_pos = np.load(f"{OUT}/test_pos.npy"); val_pos = np.load(f"{OUT}/val_pos.npy")
    hist = np.asarray((R > 0).sum(1)).ravel()
    rng = np.random.default_rng(seed)
    cand = np.where(hist >= 5)[0]
    test_users = rng.choice(cand, size=min(n_test, len(cand)), replace=False)
    rest = np.setdiff1d(cand, test_users)
    val_users = rng.choice(rest, size=min(n_val, len(rest)), replace=False)
    rel_all = {}
    for uu, ii in zip(u_all[test_pos], i_all[test_pos]):
        rel_all.setdefault(int(uu), set()).add(int(ii))
    rel_test = {int(u): rel_all[int(u)] for u in test_users if int(u) in rel_all}
    rel_all = {}
    for uu, ii in zip(u_all[val_pos], i_all[val_pos]):
        rel_all.setdefault(int(uu), set()).add(int(ii))
    rel_val = {int(u): rel_all[int(u)] for u in val_users if int(u) in rel_all}
    print("eval users: val", len(rel_val), "test", len(rel_test), flush=True)

    def score_chunk(users):
        cf = X[users] @ Y.T
        cont = np.zeros_like(cf)
        for j, uu in enumerate(users):
            sl = slice(R.indptr[uu], R.indptr[uu + 1])
            idx = R.indices[sl]
            if len(idx):
                cont[j] = V @ (V[idx] * R.data[sl][:, None]).sum(0)
        seen = [R.indices[R.indptr[u]:R.indptr[u + 1]] for u in users]
        return cf, cont, seen

    grid = [(1., 0., 0.), (.75, .25, 0.), (.5, .5, 0.), (.5, .4, .1), (.75, .15, .1), (0., 1., 0.)]
    acc = {g: [0., 0., 0.] for g in grid}
    keys = list(rel_val.keys())
    if os.path.exists(f"{OUT}/weights.json"):
        best = tuple(json.load(open(f"{OUT}/weights.json"))["best"])
        keys = []
    for s in range(0, len(keys), 250):
        users = np.array(keys[s:s + 250])
        cf, cont, seen = score_chunk(users)
        rc = _rank_rows(cf.copy(), seen); rk = _rank_rows(cont.copy(), seen)
        rp = _rank_rows(np.repeat(pop[None, :], len(users), 0), seen)
        rels = {j: rel_val[u] for j, u in enumerate(users)}
        for g in grid:
            w = np.array(g) / sum(g)
            m = _metrics(w[0] * rc + w[1] * rk + w[2] * rp, seen, rels)
            acc[g][0] += m["precision@10"]; acc[g][1] += m["recall@10"]; acc[g][2] += m["ndcg@10"]
        print(f"  val {s+len(users)}/{len(keys)}", flush=True)
    nb = int(np.ceil(len(keys) / 250)) if keys else 1
    print("val grid:")
    for g in grid:
        print("   %s P %.4f R %.4f N %.4f" % (g, acc[g][0]/nb, acc[g][1]/nb, acc[g][2]/nb))
    if keys:
        best = max(grid, key=lambda g: acc[g][2])
        json.dump({"best": list(map(float, best))}, open(f"{OUT}/weights.json", "w"))
    print("-> weights", best, flush=True)

    w = np.array(best) / sum(best)
    out = {k: [0., 0., 0.] for k in ("MostPopular", "ContentOnly", "CF-ALS", "HYBRID", "HYBRID-75/25")}
    keys = list(rel_test.keys())
    t0 = time.time()
    for s in range(0, len(keys), 100):
        users = np.array(keys[s:s + 100])
        cf, cont, seen = score_chunk(users)
        rels = {j: rel_test[u] for j, u in enumerate(users)}
        rp = np.repeat(pop[None, :], len(users), 0)
        rc_ = _rank_rows(cf.copy(), seen); rk_ = _rank_rows(cont.copy(), seen)
        rp_ = _rank_rows(rp.copy(), seen)
        wa = np.array([0.75, 0.25, 0.0])
        systems = {"MostPopular": rp, "ContentOnly": cont, "CF-ALS": cf,
                   "HYBRID": w[0]*rc_ + w[1]*rk_ + w[2]*rp_,
                   "HYBRID-75/25": wa[0]*rc_ + wa[1]*rk_ + wa[2]*rp_}
        for name, S in systems.items():
            m = _metrics(S, seen, rels)
            for j, kk in enumerate(("precision@10", "recall@10", "ndcg@10")):
                out[name][j] += m[kk]
        if s % 2500 == 0:
            print(f"  test {s+len(users)}/{len(keys)}  {time.time()-t0:.0f}s", flush=True)
    nb = int(np.ceil(len(keys) / 100))
    res = {k: {"precision@10": round(v[0]/nb, 4), "recall@10": round(v[1]/nb, 4),
               "ndcg@10": round(v[2]/nb, 4)} for k, v in out.items()}
    res["_meta"] = {"n_test_users": len(keys), "n_val_users": len(rel_val),
                    "weights": list(map(float, w)), "als": {"k": K, "alpha": ALPHA, "reg": REG},
                    "n_train_ratings": int(R.nnz), "n_items": int(R.shape[1]),
                    "n_users": int(R.shape[0]), "eval_seconds": round(time.time()-t0, 1)}
    json.dump(res, open(f"{OUT}/eval.json", "w"), indent=1)
    for k, v in res.items():
        if not k.startswith("_"):
            print("%-12s P %.4f R %.4f NDCG %.4f" % (k, v["precision@10"], v["recall@10"], v["ndcg@10"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["split", "als", "eval"])
    ap.add_argument("--epochs", type=int, default=5)
    a = ap.parse_args()
    if a.stage == "split":
        stage_split()
    elif a.stage == "als":
        stage_als(a.epochs)
    elif a.stage == "eval":
        stage_eval()
