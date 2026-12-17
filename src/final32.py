"""The re-shaped system, measured side by side with pure ALS on the same split.

shape: ALS is the ranker; content takes over for items with few ratings; popularity is
the floor for users with almost no history.

  stage a  warm leave-last-out split, 5,000 users: MostPopular / CF-ALS / FINAL
  stage b  new users: only their N OLDEST ratings as history, for N in a list, with a
           proper ALS fold-in (one user solve) rather than a raw sum of item factors
"""
import argparse, json, os, time
import numpy as np
from scipy import sparse
from pipeline32 import build_train_matrix

OUT = "work32"
K = 10
ALPHA, REG = 15.0, 0.1


def load():
    R = build_train_matrix().tocsr()
    st = np.load(f"{OUT}/als_state.npz")
    X, Y = st["X"], st["Y"]
    V = np.load(f"{OUT}/content.npy")
    n = np.asarray((R > 0).sum(0)).ravel().astype(np.float32)
    conf = n / (n + 10)
    pop = np.log1p(n) * ((np.asarray(R.sum(0)).ravel() + 20 * 3.58) / (n + 20))
    pop = (pop / pop.max()).astype(np.float32)
    return R, X, Y, V, conf, pop


def rank(s):
    return 1.0 - np.argsort(np.argsort(-s)) / (len(s) - 1)


def hit_metrics(s, seen, target, acc, k=K):
    s = s.copy()
    s[seen] = -1e9
    top = np.argpartition(-s, k)[:k]
    if target in top:
        pos = int(np.where(top == target)[0][0])
        acc[0] += 1 / k; acc[1] += 1; acc[2] += 1 / np.log2(pos + 2)


def stage_a(n_users=5000, seed=7):
    R, X, Y, V, conf, pop = load()
    u_all = np.load(f"{OUT}/u_idx.npy"); i_all = np.load(f"{OUT}/i_idx.npy")
    tp = np.load(f"{OUT}/test_pos.npy")
    rel = {}
    for u, i in zip(u_all[tp], i_all[tp]):
        rel.setdefault(int(u), set()).add(int(i))
    hist = np.asarray((R > 0).sum(1)).ravel()
    rng = np.random.default_rng(seed)
    users = rng.choice(np.where(hist >= 5)[0], size=min(n_users, int((hist >= 5).sum())), replace=False)
    names = ("MostPopular", "CF-ALS", "FINAL")
    agg = {k: [0.0, 0.0, 0.0] for k in names}
    n = 0
    t0 = time.time()
    for s in range(0, len(users), 100):
        ch = users[s:s + 100]
        cf = Y @ X[ch].T
        cont = np.zeros_like(cf)
        for j, u in enumerate(ch):
            sl = slice(R.indptr[u], R.indptr[u + 1])
            idx = R.indices[sl]
            if len(idx):
                cont[:, j] = V @ (V[idx] * R.data[sl][:, None]).sum(0)
        for j, u in enumerate(ch):
            tgt = rel.get(int(u))
            if not tgt:
                continue
            target = next(iter(tgt)); seen = R.indices[R.indptr[u]:R.indptr[u + 1]]
            rcf = rank(cf[:, j]); rct = rank(cont[:, j])
            systems = {"MostPopular": rank(pop), "CF-ALS": rcf, "FINAL": conf * rcf + (1 - conf) * rct}
            n += 1
            for name, S in systems.items():
                hit_metrics(S, seen, target, agg[name])
        if s % 1000 == 0:
            print(f"  {s+len(ch)}/{len(users)}  {time.time()-t0:.0f}s", flush=True)
    out = {k: {"precision@10": round(v[0] / n, 4), "recall@10": round(v[1] / n, 4),
               "ndcg@10": round(v[2] / n, 4)} for k, v in agg.items()}
    out["_meta"] = {"users": n, "split": "leave-last-out (warm test items)", "seconds": round(time.time() - t0, 1)}
    json.dump(out, open(f"{OUT}/final_a.json", "w"), indent=1)
    for k, v in out.items():
        print(k, v)


def stage_b(n_users=2000, hist_list=(5, 10, 20, 50), seed=13):
    R, X, Y, V, conf, pop = load()
    u_all = np.load(f"{OUT}/u_idx.npy"); i_all = np.load(f"{OUT}/i_idx.npy")
    tp = np.load(f"{OUT}/test_pos.npy")
    rel = {int(u): int(i) for u, i in zip(u_all[tp], i_all[tp])}
    T = sparse.csr_matrix((np.load(f"{OUT}/timestamps.npy").astype(np.float64),
                           (u_all, i_all)), shape=R.shape)
    YtY = Y.T @ Y + REG * np.eye(Y.shape[1])
    names = ("MostPopular", "CF-foldin", "ContentOnly", "FINAL(item-only)", "FINAL(user+item)")
    allres = {}
    if os.path.exists(f"{OUT}/final_b.json"):
        allres = {int(k): v for k, v in json.load(open(f"{OUT}/final_b.json")).items()}
    for hist_n in hist_list:
        t0 = time.time()
        per_user = np.asarray((R > 0).sum(1)).ravel()
        pool = np.where(per_user >= hist_n)[0]
        rng = np.random.default_rng(seed)
        users = rng.choice(pool, size=min(n_users, len(pool)), replace=False)
        agg = {k: [0.0, 0.0, 0.0] for k in names}
        n = 0
        for u in users:
            sl = slice(T.indptr[u], T.indptr[u + 1])
            its, tss = T.indices[sl], T.data[sl]
            if len(its) < hist_n:
                continue
            o = np.argsort(-tss)[:hist_n]   # N most recent ratings before the target
            idx = its[o]
            w = np.array([float(R[u, i]) for i in idx], dtype=np.float64)
            if len(idx) < 2:
                continue
            Yu = Y[idx]; cu = 1.0 + ALPHA * w
            A = YtY + (Yu * (cu - 1.0)[:, None]).T @ Yu
            x = np.linalg.solve(A, (Yu * cu[:, None]).sum(0))
            cf = Y @ x
            prof = (V[idx] * w[:, None]).sum(0)
            cont = V @ prof if prof.any() else np.zeros(Y.shape[0], np.float32)
            uc = len(idx) / (len(idx) + 5.0)
            rcf, rct = rank(cf), rank(cont)
            systems = {"MostPopular": rank(pop), "CF-foldin": rcf, "ContentOnly": rct,
                       "FINAL(item-only)": conf * rcf + (1 - conf) * rct,
                       "FINAL(user+item)": uc * conf * rcf + (1 - uc * conf) * rct}
            seen = np.setdiff1d(R.indices[R.indptr[u]:R.indptr[u + 1]], idx)
            target = rel.get(int(u))
            if target is None:
                continue
            n += 1
            for name, S in systems.items():
                hit_metrics(S, seen, target, agg[name])
        out = {k: {"precision@10": round(v[0] / max(n, 1), 4), "recall@10": round(v[1] / max(n, 1), 4),
                   "ndcg@10": round(v[2] / max(n, 1), 4)} for k, v in agg.items()}
        out["_meta"] = {"users": n, "history_per_user": hist_n, "seconds": round(time.time() - t0, 1)}
        allres[hist_n] = out
        print("hist", hist_n, {k: (v["recall@10"], v["ndcg@10"]) for k, v in out.items()
                               if not k.startswith("_")}, f"{time.time()-t0:.0f}s", flush=True)
        json.dump(allres, open(f"{OUT}/final_b.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True, choices=["a", "b"])
    ap.add_argument("--hists", default="5,10,20,50")
    a = ap.parse_args()
    if a.stage == "a":
        stage_a()
    else:
        stage_b(hist_list=tuple(int(x) for x in a.hists.split(",")))
