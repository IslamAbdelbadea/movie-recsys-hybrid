"""Export ml-32m artifacts, build a FAISS index and measure retrieval latency."""
import json, os, time
import numpy as np, pandas as pd, faiss
from scipy import sparse

OUT = "work32"; ART = "artifacts32"
os.makedirs(ART, exist_ok=True)

st = np.load(f"{OUT}/als_state.npz"); X, Y = st["X"], st["Y"]
V = np.load(f"{OUT}/content.npy")
cat = pd.read_pickle(f"{OUT}/catalog.pkl")
users = np.load(f"{OUT}/users.npy")
W = json.load(open(f"{OUT}/weights.json"))["best"]
print("factors", X.shape, Y.shape, "content", V.shape, "weights", W)

np.save(f"{ART}/als_item_factors.npy", Y); np.save(f"{ART}/als_user_factors.npy", X)
np.save(f"{ART}/content_vectors.npy", V); np.save(f"{ART}/users.npy", users)
cat[["movieId", "title", "year", "genres", "tmdbId", "has_tmdb"]].to_csv(f"{ART}/items.csv", index=False)
json.dump({"dataset": "ml-32m", "n_users": int(X.shape[0]), "n_items": int(Y.shape[0]),
           "als": {"factors": int(X.shape[1]), "alpha": 15.0, "reg": 0.1, "epochs": int(st["epoch"])},
           "blend": {"cf": float(W[0]), "content": float(W[1]), "pop": float(W[2])},
           "eval": json.load(open(f"{OUT}/eval.json"))}, open(f"{ART}/model.json", "w"), indent=1)

Yc = Y / np.maximum(np.linalg.norm(Y, axis=1, keepdims=True), 1e-9)
Vc = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9)
M = np.hstack([Yc, Vc]).astype(np.float32)
index = faiss.IndexFlatIP(M.shape[1]); index.add(M)
faiss.write_index(index, f"{ART}/items.faiss")
print("faiss index", index.ntotal, "x", M.shape[1], flush=True)

R = sparse.load_npz(f"{OUT}/R.npz").tocsr()
rng = np.random.default_rng(0)
probe = rng.choice(X.shape[0], size=300, replace=False)
lat = []
for u in probe:
    t = time.perf_counter()
    q = np.hstack([X[u], np.zeros(V.shape[1], np.float32)]).astype(np.float32)
    q /= max(np.linalg.norm(q), 1e-9)
    _, I = index.search(q[None, :], 100)
    seen = set(R.indices[R.indptr[u]:R.indptr[u + 1]].tolist())
    top = [i for i in I[0] if i not in seen][:10]
    lat.append((time.perf_counter() - t) * 1000)
lat = np.array(lat)
res = {"faiss": faiss.__version__, "index_items": int(index.ntotal), "dim": int(M.shape[1]),
       "requests": len(lat), "p50_ms": round(float(np.percentile(lat, 50)), 3),
       "p95_ms": round(float(np.percentile(lat, 95)), 3), "mean_ms": round(float(lat.mean()), 3)}
print(json.dumps(res)); json.dump(res, open(f"{ART}/latency_faiss.json", "w"), indent=1)
