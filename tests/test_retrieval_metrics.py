import math

from benchmarks.scifact import drop_test_duplicates
from src.evaluation.retrieval_metrics import ndcg_at_k, recall_at_k, reciprocal_rank


def test_ndcg_rewards_earlier_hits():
    assert ndcg_at_k(["a", "b"], {"a"}, 10) == 1.0
    assert math.isclose(ndcg_at_k(["b", "a"], {"a"}, 10), 1 / math.log2(3))


def test_metrics_respect_the_cutoff():
    ranked = ["x", "y", "a"]
    assert ndcg_at_k(ranked, {"a"}, 2) == 0.0
    assert recall_at_k(ranked, {"a", "b"}, 3) == 0.5
    assert reciprocal_rank(ranked, {"a"}, 2) == 0.0
    assert reciprocal_rank(ranked, {"a"}, 3) == 1 / 3


def test_no_relevant_documents_scores_zero():
    assert ndcg_at_k(["a"], set(), 5) == 0.0
    assert recall_at_k(["a"], set(), 5) == 0.0


def test_training_queries_repeated_in_test_are_dropped():
    text = {"1": "Same  claim", "2": "other claim", "3": "same claim"}
    train = {"1": {"d"}, "2": {"e"}}
    assert drop_test_duplicates(train, {"3": {"d"}}, text) == {"2": {"e"}}
