"""Ranking metrics for "find the hidden main weapon".

Each test build has exactly one correct answer (its real main weapon). A model gives
a score to every candidate weapon; we look at the **rank** of the correct one.

* Recall@k  : 1 if the correct weapon is in the top k, else 0 (averaged over builds).
              With a single correct item this is also called hit rate@k.
* NDCG@k    : 1 / log2(rank + 1) if rank <= k, else 0. Rewards ranking the answer
              *high* in the list, not just somewhere in the top k.
* MRR       : mean of 1 / rank, over the full ranking.
* Coverage@k: share of candidate weapons that appear in at least one top-k list.
              A model that always recommends the same 10 popular weapons can have a
              decent recall but is useless as an advisor; coverage exposes that.

Ties: if the correct weapon has the same score as other weapons, its rank is the
average position among the tied items (e.g. tied with 3 others right after the top
5 -> rank 7.5). Without this, a model that gives 0 to many weapons could be lucky or
unlucky depending on an arbitrary ordering.
"""

from __future__ import annotations

import numpy as np

METRICS = ("recall@1", "recall@10", "ndcg@10", "mrr")


def true_ranks(scores: np.ndarray, y: np.ndarray) -> np.ndarray:
    """1-based rank of the correct item for each row, ties counted as their average rank."""
    true_scores = scores[np.arange(len(y)), y][:, None]
    higher = (scores > true_scores).sum(axis=1)
    tied_others = (scores == true_scores).sum(axis=1) - 1
    return 1 + higher + tied_others / 2


def per_example(ranks: np.ndarray, k: int = 10) -> dict[str, np.ndarray]:
    """Metric value for each example (averaging these gives the reported metrics)."""
    in_top_k = ranks <= k
    return {
        "recall@1": (ranks <= 1).astype(float),
        f"recall@{k}": in_top_k.astype(float),
        f"ndcg@{k}": np.where(in_top_k, 1 / np.log2(ranks + 1), 0.0),
        "mrr": 1 / ranks,
    }


def top_k(scores: np.ndarray, k: int = 10) -> np.ndarray:
    """Indices of the k best items per row (unordered within the top k)."""
    k = min(k, scores.shape[1])
    return np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]


def coverage(scores: np.ndarray, k: int = 10) -> float:
    return len(np.unique(top_k(scores, k))) / scores.shape[1]


def bootstrap_ci(
    values: np.ndarray, n_boot: int = 1000, level: float = 0.95, seed: int = 0
) -> tuple[float, float]:
    """Confidence interval of the mean, by resampling examples with replacement."""
    rng = np.random.default_rng(seed)
    means = np.array(
        [values[rng.integers(0, len(values), len(values))].mean() for _ in range(n_boot)]
    )
    alpha = (1 - level) / 2
    low, high = np.quantile(means, [alpha, 1 - alpha])
    return float(low), float(high)


def evaluate(scores: np.ndarray, y: np.ndarray, k: int = 10, with_ci: bool = False) -> dict:
    """All metrics for one model on one set of builds."""
    if scores.shape != (len(y), scores.shape[1]):
        raise ValueError("scores must have one row per example")
    values = per_example(true_ranks(scores, y), k)
    result: dict = {name: float(v.mean()) for name, v in values.items()}
    result[f"coverage@{k}"] = coverage(scores, k)
    if with_ci:
        result["ci"] = {name: bootstrap_ci(v) for name, v in values.items()}
    return result
