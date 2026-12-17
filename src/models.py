"""Recommender components: popularity, content, item-item CF, implicit ALS."""
from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize


# --------------------------------------------------------------------------- #
def popularity_scores(R: sparse.csr_matrix, prior: float = 20.0) -> np.ndarray:
    """IMDb-style shrunk mean rating, scaled by log(count) so it is a ranking score."""
    n = np.asarray((R > 0).sum(0)).ravel()
    s = np.asarray(R.sum(0)).ravel()
    mu = float(R.data.mean()) if R.nnz else 0.0
    bayes = (s + prior * mu) / (n + prior)
    score = np.log1p(n) * bayes
    return (score / (score.max() + 1e-9)).astype(np.float32)


# --------------------------------------------------------------------------- #
class ContentModel:
    """Item vectors (dense, centred, L2-normalised). A user profile is the sum of the
    vectors of the movies they rated; the score is the cosine between profile and item."""

    def __init__(self, item_vectors: np.ndarray):
        self.V = item_vectors.astype(np.float32)      # (n_items, d), rows L2-normalised

    def profile(self, items: np.ndarray, weights: np.ndarray) -> np.ndarray:
        p = np.zeros(self.V.shape[1], dtype=np.float32)
        if len(items):
            p = (self.V[items] * weights[:, None]).sum(0)
        return p

    def scores_from_profile(self, p: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(p)
        if n == 0:
            return np.zeros(self.V.shape[0], dtype=np.float32)
        return (self.V @ (p / n)).astype(np.float32)

    def score_all(self, R: sparse.csr_matrix, mode: str = "rating") -> np.ndarray:
        """Dense (users x items) content score matrix."""
        Rc = R.tocoo()
        if mode == "centred":                       # weight = rating - user mean
            mean_u = np.asarray(R.sum(1)).ravel() / np.maximum(np.asarray((R > 0).sum(1)).ravel(), 1)
            w = (Rc.data - mean_u[Rc.row]).astype(np.float32)
        elif mode == "binary":
            w = np.ones_like(Rc.data, dtype=np.float32)
        else:                                       # 'rating'
            w = Rc.data.astype(np.float32)
        W = sparse.csr_matrix((w, (Rc.row, Rc.col)), shape=R.shape)
        P = np.asarray(W @ self.V, dtype=np.float32)          # (users, d)
        norms = np.linalg.norm(P, axis=1, keepdims=True)
        P = P / np.maximum(norms, 1e-9)
        return (P @ self.V.T).astype(np.float32)

    def similar_items(self, item_idx: int, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        s = self.V @ self.V[item_idx]
        order = np.argsort(-s)[: k + 1]
        order = order[order != item_idx][:k]
        return order, s[order]


# --------------------------------------------------------------------------- #
class ItemKNN:
    """Item-item CF on centred ratings (adjusted cosine), top-k neighbours per item."""

    def __init__(self, k: int = 100):
        self.k = k

    def fit(self, R: sparse.csr_matrix):
        n_u = np.asarray((R > 0).sum(1)).ravel()
        mean_u = np.asarray(R.sum(1)).ravel() / np.maximum(n_u, 1)
        Rc = R.tocoo()
        Rc.data = (Rc.data - mean_u[Rc.row]).astype(np.float32)
        self.Rc = Rc.tocsr()
        M = normalize(self.Rc.T.tocsr(), copy=True)          # items x users, L2-normalised
        nn = NearestNeighbors(n_neighbors=min(self.k + 1, M.shape[0]), metric="cosine",
                              algorithm="brute").fit(M)
        dist, ind = nn.kneighbors(M)
        sim = (1.0 - dist).astype(np.float32)
        sim[sim < 0] = 0
        rows = np.repeat(np.arange(M.shape[0]), ind.shape[1])
        self.S = sparse.csr_matrix((sim.ravel(), (rows, ind.ravel())), shape=(M.shape[0], M.shape[0]))
        return self

    def score_all(self) -> np.ndarray:
        return np.asarray((self.Rc @ self.S.T).todense(), dtype=np.float32)


# --------------------------------------------------------------------------- #
class ImplicitALS:
    """Implicit-feedback ALS (Hu, Koren & Volinsky, 2008).

    Every rated movie is a preference (p=1) with confidence 1 + alpha*rating; every
    unrated movie is a weak negative. Solved by alternating least squares."""

    def __init__(self, factors: int = 64, alpha: float = 15.0, reg: float = 0.1,
                 iters: int = 15, seed: int = 42, verbose: bool = True):
        self.k, self.alpha, self.reg, self.iters = factors, alpha, reg, iters
        self.seed, self.verbose = seed, verbose

    def fit(self, R: sparse.csr_matrix):
        rng = np.random.default_rng(self.seed)
        n_u, n_i = R.shape
        X = rng.normal(0, 0.01, (n_u, self.k)).astype(np.float64)
        Y = rng.normal(0, 0.01, (n_i, self.k)).astype(np.float64)
        C = R.tocsr().astype(np.float64)
        conf = C.copy(); conf.data = 1.0 + self.alpha * conf.data     # confidence per observation
        Rt = C.T.tocsr(); confT = conf.T.tocsr()
        eye = np.eye(self.k)

        for it in range(self.iters):
            YtY = Y.T @ Y + self.reg * eye
            for u in range(n_u):
                sl = slice(C.indptr[u], C.indptr[u + 1])
                idx = C.indices[sl]
                if len(idx) == 0:
                    continue
                cu = conf.data[sl]
                Yu = Y[idx]
                A = YtY + (Yu * (cu - 1.0)[:, None]).T @ Yu
                b = (Yu * cu[:, None]).sum(0)
                X[u] = np.linalg.solve(A, b)
            XtX = X.T @ X + self.reg * eye
            for i in range(n_i):
                sl = slice(Rt.indptr[i], Rt.indptr[i + 1])
                idx = Rt.indices[sl]
                if len(idx) == 0:
                    continue
                ci = confT.data[sl]
                Xi = X[idx]
                A = XtX + (Xi * (ci - 1.0)[:, None]).T @ Xi
                b = (Xi * ci[:, None]).sum(0)
                Y[i] = np.linalg.solve(A, b)
            if self.verbose:
                print(f"    ALS iter {it+1}/{self.iters}", flush=True)
        self.user_factors, self.item_factors = X.astype(np.float32), Y.astype(np.float32)
        return self

    def score_all(self) -> np.ndarray:
        return (self.user_factors @ self.item_factors.T).astype(np.float32)
