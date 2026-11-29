from src.job_loader import Job
from src.matching import rank_jobs


def make_job(job_id, title, required_skills, description=""):
    return Job(
        job_id=job_id,
        title=title,
        description=description,
        required_skills=required_skills,
        optional_skills=[],
        experience_level="Junior",
        location="Remote",
        job_category="Data",
    )


def test_tfidf_ranking_explains_skill_coverage_and_gaps():
    jobs = [
        make_job("A", "Python analyst", ["Python", "SQL"], "Analyze data with Python and SQL."),
        make_job("B", "Java designer", ["Java"], "Design Java user interfaces."),
    ]
    ranked = rank_jobs("Python SQL analyst", ["Python"], jobs, method="tfidf")
    assert [item["job"].job_id for item in ranked] == ["A", "B"]
    assert ranked[0]["required_skill_coverage"] == 0.5
    assert ranked[0]["matched_skills"] == ["Python"]
    assert ranked[0]["missing_required_skills"] == ["SQL"]
    assert ranked[0]["score"] == (
        0.65 * ranked[0]["similarity"] + 0.35 * 0.5
    )


def test_rank_jobs_rejects_empty_cv():
    try:
        rank_jobs("", [], [], method="tfidf")
    except ValueError as exc:
        assert "CV text is empty" in str(exc)
    else:
        raise AssertionError("Expected empty CV text to be rejected.")
