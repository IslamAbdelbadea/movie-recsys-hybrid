"""Streamix demo inference: rated movie ids -> ALS fold-in (+ content fallback) -> top-10.

    from streamix_demo import StreamixDemo
    demo = StreamixDemo("demo_artifacts")
    demo.recommend([(1, 5.0), (260, 4.0), (1196, 5.0)], k=10)

Everything it needs is in demo_artifacts/: item factors (float16), content vectors
(int8, one global scale), items.csv (the row order), and model.json (the parameters).
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

ITEM_CONF_K = 10.0


class StreamixDemo:
    def __init__(self, path: str = "demo_artifacts"):
        self.meta = json.load(open(f"{path}/model.json"))
        self.items = pd.read_csv(f"{path}/items.csv")
        self.Y = np.load(f"{path}/item_factors_f16.npy").astype(np.float32)      # (items, k)
        self.V = (np.load(f"{path}/content_vectors_i8.npy").astype(np.float32)
                  * self.meta["content_scale"])                                   # (items, d)
        self.titles = self.items.title.values
        # normalised copies, used only for picking which history movie explains a result
        self.Yn = self.Y / np.maximum(np.linalg.norm(self.Y, axis=1, keepdims=True), 1e-9)
        self.Vn = self.V / np.maximum(np.linalg.norm(self.V, axis=1, keepdims=True), 1e-9)
        self.n_ratings = self.items.n_ratings.values.astype(np.float32)
        self.conf = self.n_ratings / (self.n_ratings + ITEM_CONF_K)
        self.pos = {int(m): i for i, m in enumerate(self.items.movieId.values)}
        als = self.meta["als"]
        self.alpha, self.reg = float(als["alpha"]), float(als["reg"])
        self.k = self.Y.shape[1]
        self.YtY = self.Y.T @ self.Y + self.reg * np.eye(self.k)
        w = self.meta["blend"]
        self.w_cf, self.w_cont, self.w_pop = w["cf"], w["content"], w["pop"]

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _rank(s: np.ndarray) -> np.ndarray:
        order = np.argsort(-s)
        rk = np.empty_like(order)
        rk[order] = np.arange(len(s))
        return 1.0 - rk / (len(s) - 1)

    def _contributors(self, i: int, idx: np.ndarray, w: np.ndarray, n: int = 2):
        """Which history movies contributed most to item i's score, largest first.

        The score is a sum over history items, so this is a real additive attribution."""
        if len(idx) == 0:
            return []
        contrib = (1.0 + self.alpha * w) * (self.Y[i] @ self.Y[idx].T)
        order = np.argsort(-contrib)[:n]
        return [(int(idx[o]), float(w[o]), float(contrib[o])) for o in order]

    def _reasons(self, top, idx: np.ndarray, w: np.ndarray):
        """One line per recommendation. The top contributor is repeated at most twice, then
        the second contributor is used, so the list does not read like the same sentence
        ten times (popular movies dominate the attribution, which is true but dull)."""
        used = {}
        out = []
        for i in top:
            c = self._contributors(int(i), idx, w)
            if not c:
                out.append("Popular with everyone right now")
                continue
            pick = c[0]
            for cand in c:
                if used.get(cand[0], 0) < 2:
                    pick = cand
                    break
            j, wj, _ = pick
            used[j] = used.get(j, 0) + 1
            if self.conf[int(i)] < 0.5:
                out.append(f"Similar genre/cast to {self.titles[j]} - only "
                           f"{int(self.n_ratings[int(i)])} ratings, so content decides")
            else:
                out.append(f"Because you liked {self.titles[j]} (you rated it {wj:g})")
        return out

    def pos_of(self, title: str):
        """Row index for an exact title, for app widgets that pick by title."""
        return int(np.where(self.titles == title)[0][0])

    # --------------------------------------------------------------------- API
    def recommend(self, rated, k: int = 10, explain: bool = True) -> pd.DataFrame:
        """rated: iterable of (movieId, rating 1-5). Unknown ids are ignored."""
        idx, w = [], []
        for mid, r in rated:
            p = self.pos.get(int(mid))
            if p is not None:
                idx.append(p); w.append(float(r))
        idx = np.asarray(idx, dtype=int); w = np.asarray(w, dtype=np.float32)
        if len(idx) == 0:
            rows = self.items.iloc[np.argsort(-self.n_ratings)[:k]][["movieId", "title", "genres"]].copy()
            rows["score"] = 0.0
            if explain:
                rows["reason"] = "Popular with everyone right now"
            return rows.reset_index(drop=True)

        # ALS fold-in: one least-squares solve gives this visitor a user vector
        cu = 1.0 + self.alpha * w
        Yu = self.Y[idx]
        A = self.YtY + (Yu * (cu - 1.0)[:, None]).T @ Yu
        x = np.linalg.solve(A, (Yu * cu[:, None]).sum(0))
        cf = self.Y @ x

        prof = (self.V[idx] * w[:, None]).sum(0)
        cont = self.V @ prof if np.any(prof) else np.zeros(len(self.items), np.float32)

        score = (self.w_cf * self.conf * self._rank(cf)
                 + (self.w_cont + self.w_cf * (1.0 - self.conf)) * self._rank(cont))
        score[idx] = -1e9
        top = np.argpartition(-score, k)[:k]
        # the SET is the blend's top-k; rows are printed in descending collaborative score
        # so the number in the table matches the order it is printed in
        top = top[np.argsort(-cf[top])]

        out = self.items.iloc[top][["movieId", "title", "year", "genres", "n_ratings"]].copy()
        # the printed score is the collaborative score; the list order is the blend, which
        # for warm movies is the same thing (item confidence is ~1)
        out["score"] = np.round(cf[top], 3)
        if explain:
            out["reason"] = self._reasons(top, idx, w)
        return out.reset_index(drop=True)
