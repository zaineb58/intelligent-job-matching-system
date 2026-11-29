"""Transparent dictionary-based skill extraction using spaCy phrase matching."""

import re

import spacy
from spacy.matcher import PhraseMatcher


SKILL_ALIASES = {
    "Python": ("python",),
    "SQL": ("sql", "structured query language"),
    "Pandas": ("pandas",),
    "Data Visualization": ("data visualization", "data visualisation", "dashboarding"),
    "Statistics": ("statistics", "statistical analysis"),
    "Tableau": ("tableau",),
    "Excel": ("excel", "microsoft excel"),
    "Scikit-learn": ("scikit-learn", "scikit learn", "sklearn"),
    "Machine Learning": ("machine learning", "ml"),
    "Docker": ("docker",),
    "AWS": ("aws", "amazon web services"),
    "NLP": ("nlp", "natural language processing"),
    "spaCy": ("spacy",),
    "Transformers": ("transformers", "hugging face"),
    "Data Engineering": ("data engineering", "data engineer"),
    "Apache Spark": ("apache spark", "pyspark"),
    "REST APIs": ("rest api", "rest apis", "restful api", "restful apis"),
    "Git": ("git",),
    "Communication": ("communication", "stakeholder communication"),
    "Product Analytics": ("product analytics",),
}

ALL_SKILLS = tuple(SKILL_ALIASES)
_ALIAS_TO_CANONICAL = {
    alias.casefold(): canonical
    for canonical, aliases in SKILL_ALIASES.items()
    for alias in aliases
}
_NLP = spacy.blank("en")
_MATCHER = PhraseMatcher(_NLP.vocab, attr="LOWER")
for _canonical, _aliases in SKILL_ALIASES.items():
    _MATCHER.add(_canonical, [_NLP.make_doc(alias) for alias in _aliases])


def normalize_skill(skill: str) -> str:
    """Return a canonical dictionary name, preserving user-added skills."""
    cleaned = re.sub(r"\s+", " ", skill).strip()
    return _ALIAS_TO_CANONICAL.get(cleaned.casefold(), cleaned)


def extract_skills(text: str) -> list[str]:
    """Find dictionary skills as whole phrases, preserving dictionary order."""
    if not text.strip():
        return []
    matched_ids = {match_id for match_id, _, _ in _MATCHER(_NLP.make_doc(text))}
    return [
        skill for skill in ALL_SKILLS
        if _NLP.vocab.strings[skill] in matched_ids
    ]
