"""Streamlit interface for explainable CV-to-job recommendations."""

import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st

from src.cv_parser import extract_text_from_pdf
from src.job_loader import Job, load_jobs
from src.matching import rank_jobs
from src.skill_extractor import ALL_SKILLS, extract_skills, normalize_skill


ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Intelligent Job Matching", layout="wide")
st.title("Intelligent Job Matching")
st.caption(
    "Decision-support demo only. Relevance scores are not probabilities of being hired."
)

jobs = load_jobs(ROOT / "data" / "jobs.csv")
page = st.sidebar.radio("View", ["Recommendations", "Model comparison"])
uploaded_pdf = st.sidebar.file_uploader("Upload your CV (PDF)", type=["pdf"])


def clear_cv(ignored_fingerprint: str | None = None) -> None:
    if ignored_fingerprint is None:
        ignored_fingerprint = (
            st.session_state.get("cv_fingerprint")
            or st.session_state.get("ignored_pdf_fingerprint")
        )
    for key in ("cv_fingerprint", "cv_text", "confirmed_skills", "cv_error"):
        st.session_state.pop(key, None)
    if ignored_fingerprint:
        st.session_state["ignored_pdf_fingerprint"] = ignored_fingerprint


st.sidebar.button("Clear uploaded CV", on_click=clear_cv)

if uploaded_pdf is None:
    if st.session_state.get("cv_fingerprint"):
        clear_cv()
    st.session_state.pop("ignored_pdf_fingerprint", None)

if uploaded_pdf is not None:
    pdf_bytes = uploaded_pdf.getvalue()
    fingerprint = hashlib.sha256(pdf_bytes).hexdigest()
    if st.session_state.get("ignored_pdf_fingerprint") == fingerprint:
        if st.session_state.get("cv_error"):
            st.sidebar.error(st.session_state["cv_error"])
    elif st.session_state.get("cv_fingerprint") != fingerprint:
        st.session_state.pop("ignored_pdf_fingerprint", None)
        try:
            extracted_text = extract_text_from_pdf(pdf_bytes)
        except ValueError as exc:
            clear_cv(fingerprint)
            st.session_state["cv_error"] = str(exc)
            st.sidebar.error(str(exc))
        else:
            st.session_state["cv_fingerprint"] = fingerprint
            st.session_state["cv_text"] = extracted_text
            st.session_state["confirmed_skills"] = extract_skills(extracted_text)
            st.session_state.pop("cv_error", None)

cv_text = st.session_state.get("cv_text", "")
candidate_skills: list[str] = []
if cv_text:
    with st.expander("Review extracted CV text", expanded=False):
        st.text_area("Extracted text", cv_text, height=220, disabled=True)

    st.session_state.setdefault("confirmed_skills", extract_skills(cv_text))
    candidate_skills = st.multiselect(
        "Detected and confirmed skills",
        options=list(ALL_SKILLS),
        key="confirmed_skills",
        help="Add or remove dictionary skills to correct the extraction.",
    )
    additional = st.text_input(
        "Additional skills (comma-separated)",
        help="Use this for skills not yet included in the transparent dictionary.",
    )
    for skill in additional.split(","):
        if skill.strip():
            canonical = normalize_skill(skill)
            if canonical.casefold() not in {item.casefold() for item in candidate_skills}:
                candidate_skills.append(canonical)
else:
    st.info("Upload a text-based PDF CV to inspect its text and find matching jobs.")

categories = sorted({job.job_category for job in jobs})
levels = sorted({job.experience_level for job in jobs})
selected_categories = st.sidebar.multiselect("Job category", categories, default=categories)
selected_levels = st.sidebar.multiselect("Experience level", levels, default=levels)
filtered_jobs = [
    job for job in jobs
    if job.job_category in selected_categories and job.experience_level in selected_levels
]


def show_recommendations(ranked: list[dict]) -> None:
    if not ranked:
        st.warning("No jobs match the selected filters.")
        return
    for result in ranked:
        job: Job = result["job"]
        with st.container(border=True):
            st.subheader(job.title)
            st.caption(
                f"{job.job_category} · {job.experience_level} · {job.location} · {job.job_id}"
            )
            st.metric("Relevance score (not a hiring probability)", f"{result['score']:.1%}")
            st.write(job.description)
            st.write(
                f"**Score explanation:** 65% text similarity "
                f"({result['similarity']:.1%}) + 35% required-skill coverage "
                f"({result['required_skill_coverage']:.1%})."
            )
            left, right = st.columns(2)
            with left:
                st.markdown("**Skills found in the CV**")
                st.write(", ".join(result["candidate_skills"]) or "None detected")
                st.markdown("**Skills matching this job**")
                st.write(", ".join(result["matched_skills"]) or "None detected")
                st.markdown("**Required skills not detected**")
                st.write(", ".join(result["missing_required_skills"]) or "None")
            with right:
                st.markdown("**Optional skills not detected**")
                st.write(", ".join(result["missing_optional_skills"]) or "None")
                st.markdown("**Suggested learning priorities**")
                priorities = result["missing_required_skills"] or result["missing_optional_skills"]
                st.write(", ".join(priorities[:3]) if priorities else "No listed gaps")
            gap_data = pd.DataFrame(
                {
                    "Skill type": ["Missing required", "Missing optional"],
                    "Count": [
                        len(result["missing_required_skills"]),
                        len(result["missing_optional_skills"]),
                    ],
                }
            ).set_index("Skill type")
            st.bar_chart(gap_data, height=130)


if page == "Recommendations":
    st.header("Ranked recommendations")
    method_label = st.selectbox("Ranking method", ["TF-IDF", "Semantic embeddings"])
    if cv_text:
        method = "tfidf" if method_label == "TF-IDF" else "embedding"
        try:
            ranked = rank_jobs(cv_text, candidate_skills, filtered_jobs, method=method)
        except (ImportError, OSError, RuntimeError) as exc:
            st.error(f"Could not run {method_label}: {exc}")
        else:
            show_recommendations(ranked)
else:
    st.header("TF-IDF vs semantic embeddings")
    st.write(
        "Both methods rank the same uploaded CV against the same filtered jobs. "
        "TF-IDF rewards shared terms; embeddings can match related wording, but may "
        "miss exact skill requirements or overvalue broad topical similarity."
    )
    if cv_text:
        try:
            tfidf = rank_jobs(cv_text, candidate_skills, filtered_jobs, method="tfidf")
            embeddings = rank_jobs(cv_text, candidate_skills, filtered_jobs, method="embedding")
        except (ImportError, OSError, RuntimeError) as exc:
            st.error(f"Model comparison could not be completed: {exc}")
        else:
            tfidf_scores = {item["job"].job_id: item["score"] for item in tfidf}
            embedding_scores = {item["job"].job_id: item["score"] for item in embeddings}
            comparison = pd.DataFrame(
                [
                    {
                        "Job": item["job"].title,
                        "Job ID": item["job"].job_id,
                        "TF-IDF rank": rank,
                        "TF-IDF score": tfidf_scores[item["job"].job_id],
                        "Embedding rank": next(
                            index for index, result in enumerate(embeddings, start=1)
                            if result["job"].job_id == item["job"].job_id
                        ),
                        "Embedding score": embedding_scores[item["job"].job_id],
                    }
                    for rank, item in enumerate(tfidf, start=1)
                ]
            )
            st.dataframe(comparison, hide_index=True, use_container_width=True)
            st.caption(
                "Scores combine text similarity (65%) and required-skill coverage "
                "(35%); they are not calibrated probabilities."
            )
