import numpy as np
import pytest

from ds3_build_advisor.evaluation import bootstrap_ci, coverage, evaluate, true_ranks


def test_ranks_without_ties():
    scores = np.array([[0.1, 0.9, 0.5], [0.3, 0.2, 0.1]])
    assert true_ranks(scores, np.array([2, 0])).tolist() == [2, 1]


def test_ties_get_average_rank():
    # correct item (index 0) tied with 3 others, all below one better item
    scores = np.array([[0.0, 1.0, 0.0, 0.0, 0.0]])
    assert true_ranks(scores, np.array([0]))[0] == pytest.approx(1 + 1 + 3 / 2)


def test_metrics_values():
    # rank 1, rank 3, rank 12 (out of the top 10)
    scores = np.tile(np.arange(20, 0, -1, dtype=float), (3, 1))
    result = evaluate(scores, np.array([0, 2, 11]))
    assert result["recall@1"] == pytest.approx(1 / 3)
    assert result["recall@10"] == pytest.approx(2 / 3)
    assert result["ndcg@10"] == pytest.approx((1 + 1 / np.log2(4)) / 3)
    assert result["mrr"] == pytest.approx((1 + 1 / 3 + 1 / 12) / 3)


def test_coverage_counts_distinct_recommended_items():
    scores = np.zeros((2, 20))
    scores[0, :10] = 1  # first user: items 0-9
    scores[1, 5:15] = 1  # second user: items 5-14
    assert coverage(scores, k=10) == pytest.approx(15 / 20)


def test_bootstrap_interval_contains_mean():
    values = np.random.default_rng(1).random(500)
    low, high = bootstrap_ci(values)
    assert low < values.mean() < high
    assert high - low < 0.1
