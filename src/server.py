"""Minimal serving layer: GET /recommend/{user_id}?k=10 -> ranked movie list."""
import json
import numpy as np, pandas as pd, faiss
from fastapi import FastAPI
from scipy import sparse

ART = "artifacts32"
app = FastAPI(title="Streamix recommender")
X = np.load(f"{ART}/als_user_factors.npy")
Y = np.load(f"{ART}/als_item_factors.npy")
V = np.load(f"{ART}/content_vectors.npy")
items = pd.read_csv(f"{ART}/items.csv")
users = np.load(f"{ART}/users.npy")
meta = json.load(open(f"{ART}/model.json"))
index = faiss.read_index(f"{ART}/items.faiss")
R = sparse.load_npz("work32/R.npz").tocsr()
row_of = {int(u): i for i, u in enumerate(users)}
W = np.array([meta["blend"]["cf"], meta["blend"]["content"], meta["blend"]["pop"]])
_n = items.n_ratings.values.astype(np.float32)
CONF = _n / (_n + 10.0)


def _rank(s):
    order = np.argsort(-s)
    rk = np.empty_like(order)
    rk[order] = np.arange(len(s))
    return 1.0 - rk / (len(s) - 1)


@app.get("/health")
def health():
    return {"ok": True, "items": int(index.ntotal), "users": int(X.shape[0])}


@app.get("/recommend/{user_id}")
def recommend(user_id: int, k: int = 10):
    r = row_of.get(int(user_id))
    if r is None:
        return {"error": "unknown user_id"}
    cf = Y @ X[r]
    sl = slice(R.indptr[r], R.indptr[r + 1])
    idx, w = R.indices[sl], R.data[sl]
    prof = (V[idx] * w[:, None]).sum(0) if len(idx) else np.zeros(V.shape[1], np.float32)
    cont = V @ prof if prof.any() else np.zeros(Y.shape[0], np.float32)
    conf = CONF                                   # item-level confidence, computed at load
    score = W[0] * conf * _rank(cf) + (W[1] + W[0] * (1 - conf)) * _rank(cont)
    score[idx] = -1e9
    top = np.argpartition(-score, k)[:k]
    top = top[np.argsort(-score[top])]
    return {"user_id": int(user_id), "model": "als-32m",
            "items": items.iloc[top][["movieId", "title", "genres"]].assign(
                score=score[top].round(4)).to_dict(orient="records")}
