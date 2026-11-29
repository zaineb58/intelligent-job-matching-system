from pathlib import Path

import pandas as pd
import pytest

from src.evaluation import evaluate_labeled_pairs, ranking_metrics
from src.job_loader import load_jobs


ROOT = Path(__file__).resolve().parents[1]


def test_ranking_metrics_calculates_precision_recall_and_reciprocal_rank():
    metrics = ranking_metrics(["A", "B", "C", "D"], {"B", "C"}, k=3)
    assert metrics == {"precision@3": pytest.approx(2 / 3), "recall@3": 1.0, "mrr": 0.5}


def test_ranking_metrics_rejects_empty_relevance_set():
    with pytest.raises(ValueError, match="At least one relevant job"):
        ranking_metrics(["A"], set())


def test_evaluate_labeled_pairs_rejects_invalid_relevance_values():
    jobs = load_jobs(ROOT / "data" / "jobs.csv")
    labels = pd.DataFrame(
        {
            "candidate_id": ["candidate"],
            "cv_text": ["Python and SQL"],
            "job_id": ["DS-001"],
            "relevant": ["yes"],
        }
    )
    with pytest.raises(ValueError, match="Relevance labels must be 0 or 1"):
        evaluate_labeled_pairs(jobs, labels, method="tfidf")
