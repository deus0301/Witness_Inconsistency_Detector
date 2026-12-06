"""In-cluster pair generation and the cluster-level disagreement score."""
from __future__ import annotations

import random
from itertools import combinations
from typing import Sequence

import numpy as np

from data.schema import Claim

C = 2  # contradiction column


def cluster_pairs(members: Sequence[int], claims: Sequence[Claim], max_pairs: int | None,
                  cross_account_only: bool = True, seed: int = 42) -> list[tuple[int, int]]:
    """All (i, j) index pairs inside one cluster, optionally cross-account only.

    If there are more than ``max_pairs`` candidates a seeded random sample is returned,
    which bounds NLI cost for very large clusters.
    """
    pairs = [
        (i, j) for i, j in combinations(sorted(members), 2)
        if not cross_account_only or claims[i].account_id != claims[j].account_id
    ]
    if max_pairs and len(pairs) > max_pairs:
        pairs = sorted(random.Random(seed).sample(pairs, max_pairs))
    return pairs


def cross_cluster_pairs(emb: np.ndarray, labels: np.ndarray, claims: Sequence[Claim], k: int,
                        min_similarity: float, max_pairs: int | None = None,
                        cross_account_only: bool = True) -> list[tuple[int, int]]:
    """Extra pairs across cluster boundaries: each claim with its ``k`` most similar claims
    that sit in a different cluster (or are unclustered), if their cosine similarity is at
    least ``min_similarity``.

    Clustering only lets claims in the same cluster be compared, so two conflicting claims put
    in different clusters are never seen by the NLI model. This recovers the closest of them.
    Pairs inside one cluster are never returned (those are already scored). With
    ``max_pairs``, only the most similar pairs are kept. Embeddings must be unit-normalised.
    """
    n = len(claims)
    if k <= 0 or n < 2:
        return []
    labels = np.asarray(labels)
    sims = emb @ emb.T
    same = (labels[:, None] == labels[None, :]) & (labels[:, None] >= 0)
    blocked = same | np.eye(n, dtype=bool)
    if cross_account_only:
        accounts = np.array([c.account_id for c in claims])
        blocked |= accounts[:, None] == accounts[None, :]
    masked = np.where(blocked, -np.inf, sims)
    found: dict[tuple[int, int], float] = {}
    top = np.argsort(-masked, axis=1)[:, :k]
    for i in range(n):
        for j in top[i]:
            s = masked[i, j]
            if s >= min_similarity:
                found[(min(i, int(j)), max(i, int(j)))] = float(s)
    pairs = sorted(found, key=lambda p: -found[p])
    if max_pairs is not None and len(pairs) > max_pairs:
        pairs = pairs[:max_pairs]
    return sorted(pairs)


def disagreement_stats(probs: np.ndarray, threshold: float, weight_fraction: float = 0.5,
                       min_pairs: int = 1) -> dict[str, float | int | bool]:
    """Summarise the NLI scores of one cluster's pairs.

    ``disagreement_score = w * fraction_contradicting + (1 - w) * max_contradiction`` where
    a pair "contradicts" when its contradiction probability is >= ``threshold``. The
    cluster is flagged when at least ``min_pairs`` pairs contradict.
    """
    n = int(probs.shape[0])
    if n == 0:
        return {"n_pairs_scored": 0, "n_contradicting_pairs": 0, "contradiction_fraction": 0.0,
                "max_contradiction": 0.0, "mean_contradiction": 0.0,
                "disagreement_score": 0.0, "flagged": False}
    contra = probs[:, C]
    n_contra = int((contra >= threshold).sum())
    fraction = n_contra / n
    max_c = float(contra.max())
    return {
        "n_pairs_scored": n,
        "n_contradicting_pairs": n_contra,
        "contradiction_fraction": float(fraction),
        "max_contradiction": max_c,
        "mean_contradiction": float(contra.mean()),
        "disagreement_score": float(weight_fraction * fraction + (1 - weight_fraction) * max_c),
        "flagged": bool(n_contra >= min_pairs),
    }
