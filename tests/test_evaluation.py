import pytest

from src.evaluation import ranking_metrics


def test_ranking_metrics_calculates_precision_recall_and_reciprocal_rank():
    metrics = ranking_metrics(["A", "B", "C", "D"], {"B", "C"}, k=3)
    assert metrics == {"precision@3": pytest.approx(2 / 3), "recall@3": 1.0, "mrr": 0.5}


def test_ranking_metrics_rejects_empty_relevance_set():
    with pytest.raises(ValueError, match="At least one relevant job"):
        ranking_metrics(["A"], set())
