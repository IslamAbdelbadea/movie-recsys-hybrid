"""ml-32m cold-ITEM test: can the model surface movies that almost nobody rated?

For each low-count movie we take real users who rated it (their rating of it is held
out), build the profile from their TRAIN history only, and ask whether the movie lands
in the top-10 of the full 84,432-movie catalog.
"""
import json
import numpy as np
from scipy import sparse
from pipeline32 import build_train_matrix

OUT = "work32"
Rtr = build_train_matrix().tocsr()
Rall = sparse.load_npz(f"{OUT}/R.npz").tocsr()
st = np.load(f"{OUT}/als_state.npz"); X, Y = st["X"], st["Y"]
V = np.load(f"{OUT}/content.npy")
cnt = np.asarray((Rtr > 0).sum(0)).ravel()
hist = np.asarray((Rtr > 0).sum(1)).ravel()
pop = np.log1p(cnt) * ((np.asarray(Rtr.sum(0)).ravel() + 20 * 3.58) / (cnt + 20))

rng = np.random.default_rng(3)
cold = np.where((cnt >= 1) & (cnt <= 20))[0]
print("cold items (1-20 train ratings):", len(cold))
sample = rng.choice(cold, size=min(400, len(cold)), replace=False)
Rall_csc = Rall.tocsc()
cases = []
for it in sample:
    sl = slice(Rall_csc.indptr[it], Rall_csc.indptr[it + 1])
    raters = Rall_csc.indices[sl]
    raters = raters[hist[raters] >= 20]
    if len(raters) == 0:
        continue
    for u in rng.choice(raters, size=min(3, len(raters)), replace=False):
        cases.append((int(u), int(it)))
print("test cases:", len(cases), flush=True)

res = {k: 0 for k in ("CF-ALS", "ContentOnly", "MostPopular", "CF+content(cold rule)")}
pct = {k: [] for k in res}; r100 = {k: 0 for k in res}; r1000 = {k: 0 for k in res}
for u, it in cases:
    sl = slice(Rtr.indptr[u], Rtr.indptr[u + 1])
    idx = Rtr.indices[sl]; w = Rtr.data[sl]
    keep = idx != it                      # hold the cold movie out of the profile
    idx, w = idx[keep], w[keep]
    cf = Y @ X[u]
    prof = (V[idx] * w[:, None]).sum(0) if len(idx) else np.zeros(V.shape[1], np.float32)
    cont = V @ prof if prof.any() else np.zeros(Y.shape[0], np.float32)
    for name, S in (("CF-ALS", cf), ("ContentOnly", cont), ("MostPopular", pop),
                    ("CF+content(cold rule)", 0.5 * (Y @ X[u]) + 0.5 * cont)):
        s = S.copy(); s[idx] = -1e9
        top = np.argpartition(-s, 10)[:10]
        if it in top:
            res[name] += 1
        rank = int((s > s[it]).sum())          # how many movies beat the cold one
        pct[name].append(rank / (len(s) - 1))
        if rank < 100: r100[name] += 1
        if rank < 1000: r1000[name] += 1
n = len(cases)
out = {"cold_items_1_to_20_ratings": int(len(cold)), "test_cases": n,
       **{k: {"recall@10": round(v / n, 4), "recall@100": round(r100[k] / n, 4),
              "recall@1000": round(r1000[k] / n, 4),
              "median_rank_percentile": round(float(np.median(pct[k])), 4)} for k, v in res.items()}}
print(json.dumps(out, indent=1))
json.dump(out, open(f"{OUT}/cold_items32.json", "w"), indent=1)
