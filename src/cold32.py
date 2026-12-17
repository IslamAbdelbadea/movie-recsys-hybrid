"""ml-32m: cold-item slice + catalogue coverage@10, measured on a user sample."""
import json
import numpy as np
from scipy import sparse

OUT = "work32"
from pipeline32 import build_train_matrix
R = build_train_matrix().tocsr()   # train only: the test item must stay rankable
st = np.load(f"{OUT}/als_state.npz"); X, Y = st["X"], st["Y"]
V = np.load(f"{OUT}/content.npy")
cnt = np.asarray((R > 0).sum(0)).ravel()
u_all = np.load(f"{OUT}/u_idx.npy"); i_all = np.load(f"{OUT}/i_idx.npy")
tp = np.load(f"{OUT}/test_pos.npy")
rel = {}
for u, i in zip(u_all[tp], i_all[tp]):
    rel.setdefault(int(u), set()).add(int(i))
hist = np.asarray((R > 0).sum(1)).ravel()
rng = np.random.default_rng(11)
cand = np.where(hist >= 5)[0]
users = rng.choice(cand, size=2000, replace=False)

buckets = {"cold_item<=5_ratings": [], "mid_item_6_50": [], "warm_item_>50": []}
picked = {k: np.zeros(Y.shape[0], dtype=bool) for k in ("CF-ALS", "ContentOnly", "HYBRID-cold-rule")}
nrat = np.asarray((R > 0).sum(0)).ravel().astype(np.float32); conf = nrat / (nrat + 10)
hit = {"cold_item<=5_ratings": 0, "mid_item_6_50": 0, "warm_item_>50": 0}
tot = {k: 0 for k in buckets}
t0 = __import__("time").time()
for s in range(0, len(users), 100):
    ch = users[s:s + 100]
    cf = Y @ X[ch].T                      # items x users
    cont = np.zeros_like(cf)
    for j, u in enumerate(ch):
        sl = slice(R.indptr[u], R.indptr[u + 1])
        idx = R.indices[sl]
        if len(idx):
            cont[:, j] = V @ (V[idx] * R.data[sl][:, None]).sum(0)
    for j, u in enumerate(ch):
        seen = R.indices[R.indptr[u]:R.indptr[u + 1]]
        cfs = cf[:, j].copy(); cts = cont[:, j].copy()
        cfs[seen] = -1e9; cts[seen] = -1e9
        rcf = 1.0 - np.argsort(np.argsort(-cfs)) / (len(cfs) - 1)
        rct = 1.0 - np.argsort(np.argsort(-cts)) / (len(cts) - 1)
        hyb = 0.5 * conf * rcf + 0.5 * (1 + (1 - conf)) * rct
        hyb[seen] = -1e9
        for name, S in (("CF-ALS", cfs), ("ContentOnly", cts), ("HYBRID-cold-rule", hyb)):
            top = np.argpartition(-S, 10)[:10]
            picked[name][top] = True
            if name == "CF-ALS":
                items = rel.get(int(u))
                if items:
                    it = next(iter(items))
                    b = ("cold_item<=5_ratings" if cnt[it] <= 5 else
                         "mid_item_6_50" if cnt[it] <= 50 else "warm_item_>50")
                    tot[b] += 1
                    if it in top:
                        hit[b] += 1
print(f"{len(users)} users in {__import__('time').time()-t0:.0f}s")
out = {"users": int(len(users)),
       "coverage_at_10": {k: round(float(v.mean()), 4) for k, v in picked.items()},
       "cold_item_slice": {b: {"users": tot[b], "recall@10": round(hit[b] / max(tot[b], 1), 4)}
                           for b in tot}}
print(json.dumps(out, indent=1))
json.dump(out, open(f"{OUT}/cold32.json", "w"), indent=1)
