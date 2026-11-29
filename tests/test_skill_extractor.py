from src.skill_extractor import extract_skills, normalize_skill


def test_extract_skills_matches_aliases_and_avoids_partial_words():
    found = extract_skills(
        "Built an NLP pipeline with sklearn and Amazon Web Services; "
        "also worked with nosql systems."
    )
    assert found == ["Scikit-learn", "AWS", "NLP"]
    assert normalize_skill("sklearn") == "Scikit-learn"


def test_extract_skills_handles_empty_text():
    assert extract_skills("") == []
