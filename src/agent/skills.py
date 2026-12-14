"""Normalize skill labels and count each skill at most once per posting."""

import re
import unicodedata
from collections import Counter
from typing import Any


TOP_SKILL_LIMIT = 15

# Map common abbreviations and spelling variants to one readable skill name.
SKILL_ALIASES = {
    "amazon web services": "AWS",
    "aws": "AWS",
    "ci/cd": "CI/CD",
    "ci cd": "CI/CD",
    "gcp": "Google Cloud Platform",
    "google cloud": "Google Cloud Platform",
    "javascript": "JavaScript",
    "js": "JavaScript",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "machine learning": "Machine Learning",
    "ml": "Machine Learning",
    "microsoft sql server": "Microsoft SQL Server",
    "ms sql": "Microsoft SQL Server",
    "mssql": "Microsoft SQL Server",
    "node js": "Node.js",
    "node.js": "Node.js",
    "nodejs": "Node.js",
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "react.js": "React",
    "reactjs": "React",
    "sql server": "Microsoft SQL Server",
    "typescript": "TypeScript",
    "ts": "TypeScript",
}


def rank_skills(
    posting_ids: list[str], skills_by_posting: dict[str, list[str]]
) -> dict[str, Any]:
    """Return per-posting extractions and the 15 most frequent normalized skills."""
    counts: Counter[str] = Counter()
    display_names: dict[str, str] = {}
    per_posting: list[dict[str, Any]] = []
    postings_with_skills = 0

    for posting_id in posting_ids:
        unique_skills: dict[str, str] = {}
        for raw_skill in skills_by_posting.get(posting_id, []):
            cleaned = str(raw_skill).strip()
            if not cleaned:
                continue

            identity = _skill_identity(cleaned)
            display = SKILL_ALIASES.get(identity, cleaned)
            key = _skill_identity(display)
            unique_skills.setdefault(key, display)
            display_names.setdefault(key, display)

        # A set-like map means repeated mentions count once in this posting.
        counts.update(unique_skills.keys())
        if unique_skills:
            postings_with_skills += 1
        per_posting.append(
            {
                "posting_id": posting_id,
                "skills": sorted(unique_skills.values(), key=str.casefold),
            }
        )

    posting_count = len(posting_ids)
    top_skills = [
        {
            "skill": display_names[key],
            "count": count,
            "percent_of_postings": (
                round(count / posting_count * 100, 1) if posting_count else 0.0
            ),
        }
        for key, count in sorted(
            counts.items(),
            key=lambda item: (-item[1], display_names[item[0]].casefold()),
        )[:TOP_SKILL_LIMIT]
    ]
    return {
        "posting_count": posting_count,
        "postings_with_skills": postings_with_skills,
        "counting_note": "Each skill is counted once per posting; percentages use all relevant postings.",
        "top_skills": top_skills,
        "posting_skill_extractions": per_posting,
    }


def _skill_identity(value: str) -> str:
    """Case-fold and normalize spacing so spelling and case variants can be merged."""
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return re.sub(r"\s+", " ", normalized).strip()
