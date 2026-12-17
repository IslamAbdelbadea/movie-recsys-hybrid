"""Memory-lean prep for ml-32m: 32M ratings -> sparse matrix + id maps (int32)."""
import os, time, json
import numpy as np, pandas as pd
from scipy import sparse

OUT = "work32"
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
if os.path.exists(f"{OUT}/R.npz"):
    print("R.npz exists, skip"); raise SystemExit

us, ms, rs, ts = [], [], [], []
n = 0
for ch in pd.read_csv("data/ml-32m/ratings.csv", chunksize=4_000_000,
                      dtype={"userId": np.int32, "movieId": np.int32,
                             "rating": np.float32, "timestamp": np.int32}):
    us.append(ch.userId.values); ms.append(ch.movieId.values)
    rs.append(ch.rating.values); ts.append(ch.timestamp.values)
    n += len(ch)
    print(f"  read {n} rows  {time.time()-t0:.0f}s", flush=True)
u = np.concatenate(us); m = np.concatenate(ms); r = np.concatenate(rs); t = np.concatenate(ts)
del us, ms, rs, ts
uu, ui = np.unique(u, return_inverse=True); mi, ii = np.unique(m, return_inverse=True)
print("users", len(uu), "items", len(mi), f"{time.time()-t0:.0f}s", flush=True)
R = sparse.csr_matrix((r, (ui.astype(np.int32), ii.astype(np.int32))), shape=(len(uu), len(mi)))
np.save(f"{OUT}/users.npy", uu); np.save(f"{OUT}/items.npy", mi)
sparse.save_npz(f"{OUT}/R.npz", R)
np.save(f"{OUT}/timestamps.npy", t)
json.dump({"n_ratings": int(R.nnz), "n_users": int(R.shape[0]), "n_items": int(R.shape[1]),
           "ts_min": int(t.min()), "ts_max": int(t.max()),
           "prep_seconds": round(time.time()-t0, 1)}, open(f"{OUT}/meta.json", "w"), indent=1)
print("saved", R.shape, R.nnz, f"{time.time()-t0:.0f}s")
