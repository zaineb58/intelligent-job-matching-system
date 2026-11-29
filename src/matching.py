"""Explainable TF-IDF and semantic job ranking."""

from functools import lru_cache
from typing import Literal, Sequence

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.job_loader import Job
from src.skill_extractor import normalize_skill


MatchMethod = Literal["tfidf", "embedding"]
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RANDOM_SEED = 42
SIMILARITY_WEIGHT = 0.65
SKILL_COVERAGE_WEIGHT = 0.35


@lru_cache(maxsize=2)
def _load_embedding_model(model_name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def _job_document(job: Job) -> str:
    skills = job.required_skills + job.optional_skills
    return " ".join((job.title, job.description, " ".join(skills)))


def rank_jobs(
    cv_text: str,
    candidate_skills: Sequence[str],
    jobs: Sequence[Job],
    method: MatchMethod = "tfidf",
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> list[dict]:
    """Rank jobs by 65% text similarity and 35% required-skill coverage."""
    if not cv_text.strip():
        raise ValueError("CV text is empty; provide readable text before matching.")
    if method not in ("tfidf", "embedding"):
        raise ValueError(f"Unsupported matching method: {method}")
    if not jobs:
        return []

    candidate_skill_names = list(dict.fromkeys(normalize_skill(skill) for skill in candidate_skills))
    normalized_candidate_skills = {skill.casefold() for skill in candidate_skill_names}
    profile_document = f"{cv_text}\nSkills: {' '.join(candidate_skills)}"
    job_documents = [_job_document(job) for job in jobs]

    if method == "tfidf":
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        vectors = vectorizer.fit_transform([profile_document, *job_documents])
        similarities = cosine_similarity(vectors[0:1], vectors[1:]).ravel()
    else:
        model = _load_embedding_model(model_name)
        vectors = model.encode(
            [profile_document, *job_documents],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        similarities = cosine_similarity(vectors[0:1], vectors[1:]).ravel()

    ranked = []
    for job, similarity in zip(jobs, similarities):
        required = list(dict.fromkeys(normalize_skill(skill) for skill in job.required_skills))
        optional = list(dict.fromkeys(normalize_skill(skill) for skill in job.optional_skills))
        matched = sorted(
            (
                skill for skill in required + optional
                if skill.casefold() in normalized_candidate_skills
            ),
            key=str.casefold,
        )
        missing_required = [skill for skill in required if skill.casefold() not in normalized_candidate_skills]
        missing_optional = [skill for skill in optional if skill.casefold() not in normalized_candidate_skills]
        coverage = (
            sum(skill.casefold() in normalized_candidate_skills for skill in required) / len(required)
            if required else 0.0
        )
        similarity_score = max(0.0, min(1.0, float(similarity)))
        score = SIMILARITY_WEIGHT * similarity_score + SKILL_COVERAGE_WEIGHT * coverage
        ranked.append(
            {
                "job": job,
                "score": score,
                "similarity": similarity_score,
                "required_skill_coverage": coverage,
                "candidate_skills": candidate_skill_names,
                "matched_skills": matched,
                "missing_required_skills": missing_required,
                "missing_optional_skills": missing_optional,
            }
        )

    return sorted(ranked, key=lambda item: (-item["score"], item["job"].job_id))
