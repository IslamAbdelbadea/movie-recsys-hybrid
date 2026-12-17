"""Serving code: load the exported artifacts and produce a top-10 list.

    rec = StreamixRecommender("artifacts")
    rec.recommend([(1, 5.0), (260, 4.0), (1196, 5.0)], k=10)   # movieId, rating
    rec.similar(1, k=10)                                        # "more like this"

The blend is the one tuned offline (model.json -> blend), plus two serving rules that
do not change how warm items rank:
  * per-item confidence  conf_i = n_i / (n_i + 10)  -- how much the collaborative
    signal can be trusted for that movie; cold movies hand their weight to content.
  (There is deliberately no per-user content term: it was measured to cost 40% of
  recall for users with little history, so the collaborative fold-in is used as-is.)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ITEM_CONF_K = 10.0


class StreamixRecommender:
    def __init__(self, artifacts: str = "artifacts"):
        a = Path(artifacts)
        self.meta = json.load(open(a / "model.json"))
        self.items = pd.read_csv(a / "items.csv")
        self.V = np.load(a / "content_vectors.npy")
        self.ifac = np.load(a / "als_item_factors.npy")
        self.ufac = np.load(a / "als_user_factors.npy")
        nb = np.load(a / "item_neighbours.npz")
        self.nb_idx, self.nb_sim = nb["idx"], nb["sim"]
        self.movie_ids = self.items.movieId.values
        self.pos = {m: i for i, m in enumerate(self.movie_ids)}
        self.n_ratings = self.items.n_ratings.values.astype(np.float32)
        self.pop = self.items.popularity.values.astype(np.float32)
        b = self.meta["blend"]
        self.w = np.array([b["cf"], b["content"], b["pop"]], dtype=np.float32)
        self.item_conf = self.n_ratings / (self.n_ratings + ITEM_CONF_K)

    # ------------------------------------------------------------------ utils
    def _rank(self, s: np.ndarray, exclude: set[int]) -> np.ndarray:
        s = np.array(s, dtype=np.float32, copy=True)
        if exclude:
            s[list(exclude)] = -1e9
        order = np.argsort(-s)
        ranks = np.empty_like(order)
        ranks[order] = np.arange(len(s))
        return 1.0 - ranks / (len(s) - 1)

    def _profile(self, idx: np.ndarray, w: np.ndarray):
        if len(idx) == 0:
            return np.zeros(self.V.shape[1], np.float32), np.zeros(self.ifac.shape[1], np.float32)
        cont = (self.V[idx] * w[:, None]).sum(0)
        cf = (self.ifac[idx] * w[:, None]).sum(0)
        return cont, cf

    # -------------------------------------------------------------- main API
    def recommend(self, history, k: int = 10, exclude=None, explain: bool = False):
        """history: iterable of (movieId, rating). Unknown movieIds are ignored."""
        idx, w = [], []
        for mid, rating in history:
            p = self.pos.get(int(mid))
            if p is not None:
                idx.append(p); w.append(float(rating))
        idx = np.asarray(idx, dtype=int); w = np.asarray(w, dtype=np.float32)
        seen = set(idx.tolist())
        if exclude:
            seen |= {self.pos[int(m)] for m in exclude if int(m) in self.pos}

        cont_p, cf_p = self._profile(idx, w)
        s_cf = self.ifac @ cf_p if cf_p.any() else np.zeros(len(self.movie_ids), np.float32)
        s_cont = self.V @ cont_p if cont_p.any() else np.zeros(len(self.movie_ids), np.float32)
        r_cf, r_cont = self._rank(s_cf, seen), self._rank(s_cont, seen)
        r_pop = self._rank(self.pop, seen)

        # Measured rule (see README part 3): content takes over only for items with few
        # ratings. Giving content weight for a USER with little history cost 40% of recall
        # on 32M (0.0440 vs 0.0730 recall@10 at 5 ratings), so there is no user-level term.
        final = (self.w[0] * self.item_conf * r_cf
                 + self.w[1] * (1.0 - self.item_conf) * r_cont
                 + self.w[2] * r_pop)
        top = np.argsort(-final)[:k]
        out = self.items.iloc[top][["movieId", "title", "year", "genres", "n_ratings"]].copy()
        out["score"] = final[top].round(4)
        if explain:
            out["from_content"] = r_cont[top].round(3)
            out["from_collab"] = (self.item_conf[top] * r_cf[top]).round(3)
        return out.reset_index(drop=True)

    def similar(self, movie_id: int, k: int = 10):
        """Hybrid 'more like this': content similarity + co-rating neighbours."""
        p = self.pos.get(int(movie_id))
        if p is None:
            raise KeyError(movie_id)
        s = 0.6 * (self.V @ self.V[p]) + 0.4 * self._neighbour_scores(p)
        s[p] = -1e9
        top = np.argsort(-s)[:k]
        out = self.items.iloc[top][["movieId", "title", "year", "genres", "n_ratings"]].copy()
        out["score"] = s[top].round(4)
        return out.reset_index(drop=True)

    def _neighbour_scores(self, p: int) -> np.ndarray:
        s = np.zeros(len(self.movie_ids), dtype=np.float32)
        s[self.nb_idx[p]] = self.nb_sim[p]
        return s


if __name__ == "__main__":
    rec = StreamixRecommender()
    print(rec.recommend([(1, 5.0), (260, 4.0), (1196, 5.0), (1210, 5.0)], k=10))
    print()
    print(rec.similar(1, k=5))
