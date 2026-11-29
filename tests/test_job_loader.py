from pathlib import Path

import pytest

from src.job_loader import load_jobs


ROOT = Path(__file__).resolve().parents[1]


def test_load_jobs_reads_normalized_sample_data():
    jobs = load_jobs(ROOT / "data" / "jobs.csv")
    assert len(jobs) == 6
    assert jobs[0].job_id == "DS-001"
    assert jobs[0].required_skills == ["Python", "SQL", "Pandas", "Data Visualization"]


def test_load_jobs_rejects_malformed_skill_json(tmp_path):
    path = tmp_path / "jobs.csv"
    path.write_text(
        "job_id,title,description,required_skills,optional_skills,"
        "experience_level,location,job_category\n"
        'J-1,Title,Description,"not-json",[],Junior,Remote,Data\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not valid JSON"):
        load_jobs(path)
