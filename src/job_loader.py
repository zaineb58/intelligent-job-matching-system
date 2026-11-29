"""Loading and validating the normalized CSV job dataset."""

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = {
    "job_id",
    "title",
    "description",
    "required_skills",
    "optional_skills",
    "experience_level",
    "location",
    "job_category",
}


@dataclass(frozen=True)
class Job:
    job_id: str
    title: str
    description: str
    required_skills: list[str]
    optional_skills: list[str]
    experience_level: str
    location: str
    job_category: str


def _parse_skills(value: object, column: str, job_id: str) -> list[str]:
    try:
        skills = json.loads(value) if isinstance(value, str) else value
    except json.JSONDecodeError as exc:
        raise ValueError(f"{column} for job {job_id} is not valid JSON.") from exc
    if not isinstance(skills, list) or not all(
        isinstance(skill, str) and skill.strip() for skill in skills
    ):
        raise ValueError(f"{column} for job {job_id} must be a JSON string array.")
    return [skill.strip() for skill in skills]


def load_jobs(path: str | Path) -> list[Job]:
    """Load jobs from CSV and reject malformed rows with actionable errors."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing_columns = REQUIRED_COLUMNS - set(frame.columns)
    if missing_columns:
        raise ValueError(f"Job CSV is missing columns: {', '.join(sorted(missing_columns))}")
    if frame.empty:
        raise ValueError("The job dataset contains no jobs.")
    if frame["job_id"].duplicated().any():
        raise ValueError("The job dataset contains duplicate job_id values.")

    jobs = []
    for row in frame.to_dict(orient="records"):
        for field in REQUIRED_COLUMNS - {"required_skills", "optional_skills"}:
            if not row[field].strip():
                raise ValueError(f"{field} is empty for job {row['job_id']}.")
        jobs.append(
            Job(
                job_id=row["job_id"].strip(),
                title=row["title"].strip(),
                description=row["description"].strip(),
                required_skills=_parse_skills(row["required_skills"], "required_skills", row["job_id"]),
                optional_skills=_parse_skills(row["optional_skills"], "optional_skills", row["job_id"]),
                experience_level=row["experience_level"].strip(),
                location=row["location"].strip(),
                job_category=row["job_category"].strip(),
            )
        )
    return jobs
