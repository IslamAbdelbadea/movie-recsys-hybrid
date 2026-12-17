"""Second pass over ml-32m: save per-rating user/item indices in CSV order plus a
leave-last-out split (test = last rating per user, val = the one before)."""
import os, time, json
import numpy as np, pandas as pd
from scipy import sparse

OUT = "work32"; t0 = time.time()
if os.path.exists(f"{OUT}/u_idx.npy"):
    print("already done, skip"); raise SystemExit
users = np.load(f"{OUT}/users.npy"); items = np.load(f"{OUT}/items.npy")
uidx = {int(u): i for i, u in enumerate(users)}
iidx = {int(m): i for i, m in enumerate(items)}

us, ms, rs, ts = [], [], [], []
for ch in pd.read_csv("data/ml-32m/ratings.csv", chunksize=4_000_000,
                      dtype={"userId": np.int32, "movieId": np.int32,
                             "rating": np.float32, "timestamp": np.int32}):
    us.append(np.fromiter((uidx[int(v)] for v in ch.userId.values), np.int32, len(ch)))
    ms.append(np.fromiter((iidx[int(v)] for v in ch.movieId.values), np.int32, len(ch)))
    rs.append(ch.rating.values); ts.append(ch.timestamp.values)
u = np.concatenate(us); i = np.concatenate(ms); r = np.concatenate(rs); t = np.concatenate(ts)
np.save(f"{OUT}/u_idx.npy", u); np.save(f"{OUT}/i_idx.npy", i)
np.save(f"{OUT}/rating.npy", r); np.save(f"{OUT}/timestamps.npy", t)
print("saved indices", len(u), f"{time.time()-t0:.0f}s", flush=True)

# leave-last-out: newest rating per user = test, second newest = val
order = np.lexsort((t, u))                    # sort by user then timestamp
u_s, t_s, i_s = u[order], t[order], i[order]
last = np.r_[np.diff(u_s) != 0, True]
test_pos = np.where(last)[0]
val_pos = test_pos - 1
val_pos = val_pos[val_pos >= 0]
val_pos = val_pos[u_s[val_pos] == u_s[np.minimum(val_pos + 1, len(u_s) - 1)]]
np.save(f"{OUT}/test_u.npy", u_s[test_pos]); np.save(f"{OUT}/test_i.npy", i_s[test_pos])
np.save(f"{OUT}/val_u.npy", u_s[val_pos]); np.save(f"{OUT}/val_i.npy", i_s[val_pos])
json.dump({"n_test": int(len(test_pos)), "n_val": int(len(val_pos)),
           "seconds": round(time.time() - t0, 1)}, open(f"{OUT}/split_meta.json", "w"), indent=1)
print("split: test", len(test_pos), "val", len(val_pos), f"{time.time()-t0:.0f}s")
