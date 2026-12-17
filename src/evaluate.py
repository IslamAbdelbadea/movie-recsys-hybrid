"""Splits and ranking metrics.

All matrices are chunked over users so a 6040 x 3706 score matrix fits comfortably
in memory, and metrics follow the standard definitions used in recommender papers:
  precision@k = hits in top-k / k
  recall@k    = hits in top-k / number of held-out items for that user
  ndcg@k      = DCG@k / IDCG@k with binary relevance
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CHUNK = 1024


def leave_last_out(ratings: pd.DataFrame):
    """test = each user's most recent rating, val = the one before it, train = the rest."""
    df = ratings.sort_values(["userId", "timestamp", "movieId"])
    test = df.groupby("userId").tail(1)
    rest = df.drop(test.index).sort_values(["userId", "timestamp", "movieId"])
    val = rest.groupby("userId").tail(1)
    train = rest.drop(val.index)
    return train, val, test


def temporal_80_20(ratings: pd.DataFrame):
    """test = each user's most recent 20% of ratings, val = last item of the older 80%."""
    df = ratings.sort_values(["userId", "timestamp", "movieId"]).reset_index(drop=True)
    order = df.groupby("userId").cumcount(ascending=False)
    size = df.groupby("userId").userId.transform("size")
    take_n = np.maximum(1, np.round(0.2 * size)).astype(int)
    is_test = order < take_n
    test = df[is_test]
    rest = df[~is_test].sort_values(["userId", "timestamp", "movieId"])
    val = rest.groupby("userId").tail(1)
    train = rest.drop(val.index)
    return train, val, test


def to_relevance(pairs: pd.DataFrame) -> dict:
    """DataFrame with integer columns u, i -> {user index: array of held-out item indices}."""
    rel = {}
    for u, i in zip(pairs.u.values, pairs.i.values):
        rel.setdefault(int(u), []).append(int(i))
    return {u: np.asarray(v) for u, v in rel.items()}


def rank_normalise(scores: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """Per-user rank in [0,1] (1 = best). Rank, not z-score, so components with very
    different scales can be added safely. Seen items are pushed to the bottom."""
    out = np.empty_like(scores, dtype=np.float32)
    n = scores.shape[1]
    base = np.arange(n, dtype=np.int64)[None, :]
    for s in range(0, scores.shape[0], CHUNK):
        blk = np.array(scores[s:s + CHUNK], dtype=np.float32, copy=True)
        blk[seen[s:s + CHUNK]] = -1e9
        order = np.argsort(-blk, axis=1)
        ranks = np.empty_like(order)
        np.put_along_axis(ranks, order, np.broadcast_to(base, order.shape), axis=1)
        out[s:s + CHUNK] = (1.0 - ranks / (n - 1)).astype(np.float32)
    return out


def evaluate(scores: np.ndarray, seen: np.ndarray, rel: dict, k: int = 10) -> dict:
    """Ranking metrics over the full catalog, seen items excluded."""
    users = np.array(sorted(rel.keys()))
    prec = rec = ndcg = 0.0
    for s in range(0, scores.shape[0], CHUNK):
        blk = np.array(scores[s:s + CHUNK], dtype=np.float32, copy=True)
        blk[seen[s:s + CHUNK]] = -1e9
        top = np.argpartition(-blk, k, axis=1)[:, :k]
        for row in range(blk.shape[0]):
            u = s + row
            items = rel.get(u)
            if items is None:
                continue
            relevant = set(items.tolist())
            hits = [pos for pos, it in enumerate(top[row].tolist()) if it in relevant]
            prec += len(hits) / k
            rec += len(hits) / len(relevant)
            idcg = sum(1.0 / np.log2(j + 2) for j in range(min(len(relevant), k)))
            ndcg += sum(1.0 / np.log2(p + 2) for p in hits) / idcg if idcg else 0.0
    n = len(users)
    return {"precision@10": round(prec / n, 4), "recall@10": round(rec / n, 4),
            "ndcg@10": round(ndcg / n, 4), "n_users": int(n)}


def coverage(scores: np.ndarray, seen: np.ndarray, k: int = 10) -> float:
    """Share of the catalog that appears in at least one user's top-k."""
    picked = np.zeros(scores.shape[1], dtype=bool)
    for s in range(0, scores.shape[0], CHUNK):
        blk = np.array(scores[s:s + CHUNK], dtype=np.float32, copy=True)
        blk[seen[s:s + CHUNK]] = -1e9
        top = np.argpartition(-blk, k, axis=1)[:, :k]
        picked[top.ravel()] = True
    return round(float(picked.mean()), 4)
