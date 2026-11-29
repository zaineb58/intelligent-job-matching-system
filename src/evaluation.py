"""Ranking metrics for the manually labeled CV-job relevance examples."""

from collections.abc import Sequence

import pandas as pd

from src.job_loader import Job
from src.matching import MatchMethod, rank_jobs
from src.skill_extractor import extract_skills


def ranking_metrics(
    ranked_job_ids: Sequence[str],
    relevant_job_ids: set[str],
    k: int = 3,
) -> dict[str, float]:
    if k < 1:
        raise ValueError("k must be at least 1.")
    if not relevant_job_ids:
        raise ValueError("At least one relevant job is required to calculate metrics.")
    top_k = list(ranked_job_ids[:k])
    hits = sum(job_id in relevant_job_ids for job_id in top_k)
    first_relevant_rank = next(
        (rank for rank, job_id in enumerate(ranked_job_ids, start=1) if job_id in relevant_job_ids),
        None,
    )
    return {
        f"precision@{k}": hits / k,
        f"recall@{k}": hits / len(relevant_job_ids),
        "mrr": 1.0 / first_relevant_rank if first_relevant_rank else 0.0,
    }


def evaluate_labeled_pairs(
    jobs: Sequence[Job],
    labels: pd.DataFrame,
    method: MatchMethod,
    k: int = 3,
) -> dict[str, float]:
    """Macro-average the ranking metrics over candidate profiles."""
    required = {"candidate_id", "cv_text", "job_id", "relevant"}
    missing = required - set(labels.columns)
    if missing:
        raise ValueError(f"Relevance labels are missing columns: {', '.join(sorted(missing))}")
    job_ids = {job.job_id for job in jobs}
    unknown_ids = set(labels["job_id"]) - job_ids
    if unknown_ids:
        raise ValueError(f"Relevance labels reference unknown jobs: {', '.join(sorted(unknown_ids))}")
    relevance_values = set(labels["relevant"].astype(str).str.strip())
    if relevance_values - {"0", "1"}:
        raise ValueError("Relevance labels must be 0 or 1.")

    per_candidate = []
    for candidate_id, group in labels.groupby("candidate_id", sort=True):
        if group["cv_text"].nunique() != 1:
            raise ValueError(f"Candidate {candidate_id} has inconsistent CV text.")
        relevant = set(group.loc[group["relevant"].astype(int) == 1, "job_id"])
        if not relevant:
            raise ValueError(f"Candidate {candidate_id} has no relevant job labels.")
        text = group["cv_text"].iloc[0]
        ranking = rank_jobs(text, extract_skills(text), jobs, method=method)
        per_candidate.append(
            ranking_metrics([item["job"].job_id for item in ranking], relevant, k=k)
        )

    if not per_candidate:
        raise ValueError("The relevance label dataset contains no candidates.")
    return {
        metric: sum(row[metric] for row in per_candidate) / len(per_candidate)
        for metric in per_candidate[0]
    }
