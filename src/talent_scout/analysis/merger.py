"""Deterministic merging of parallel batch extractions into verified MarketMetrics."""

from __future__ import annotations

import re
from collections import Counter
from datetime import UTC, datetime, timedelta
from typing import Any

from talent_scout.analysis.salary import compute_compensation_stats
from talent_scout.schemas import (
    BatchExtraction,
    EmployerStat,
    JobPosting,
    MarketMetrics,
    SkillStat,
)

# Canonical skill alias table so spelling variants never fragment skill counts.
CANONICAL_SKILLS: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "postgre sql": "PostgreSQL",
    "psql": "PostgreSQL",
    "mysql": "MySQL",
    "mssql": "SQL Server",
    "ms sql": "SQL Server",
    "sql server": "SQL Server",
    "t-sql": "SQL Server",
    "tsql": "SQL Server",
    "sql": "SQL",
    "structured query language": "SQL",
    "python": "Python",
    "python3": "Python",
    "python 3": "Python",
    "r": "R",
    "r programming": "R",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "ms power bi": "Power BI",
    "microsoft power bi": "Power BI",
    "tableau": "Tableau",
    "excel": "Microsoft Excel",
    "ms excel": "Microsoft Excel",
    "microsoft excel": "Microsoft Excel",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ecmascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "react": "React",
    "reactjs": "React",
    "react.js": "React",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "azure": "Microsoft Azure",
    "microsoft azure": "Microsoft Azure",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "docker": "Docker",
    "git": "Git",
    "github": "Git",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "ai": "AI",
    "artificial intelligence": "AI",
    "llm": "LLMs",
    "llms": "LLMs",
    "large language models": "LLMs",
    "nlp": "NLP",
    "natural language processing": "NLP",
    "sklearn": "scikit-learn",
    "scikit-learn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "tf": "TensorFlow",
    "tensorflow": "TensorFlow",
    "pytorch": "PyTorch",
    "pandas": "pandas",
    "numpy": "NumPy",
    "spark": "Apache Spark",
    "pyspark": "Apache Spark",
    "apache spark": "Apache Spark",
    "airflow": "Apache Airflow",
    "apache airflow": "Apache Airflow",
    "snowflake": "Snowflake",
    "dbt": "dbt",
    "looker": "Looker",
    "etl": "ETL",
    "elt": "ELT",
    "data visualization": "Data Visualization",
    "data visualisation": "Data Visualization",
    "statistics": "Statistics",
    "statistical analysis": "Statistics",
    "a/b testing": "A/B Testing",
    "ab testing": "A/B Testing",
    "java": "Java",
    "c++": "C++",
    "cpp": "C++",
    "c#": "C#",
    "csharp": "C#",
    "go": "Go",
    "golang": "Go",
    "terraform": "Terraform",
    "linux": "Linux",
    "rest api": "REST APIs",
    "rest apis": "REST APIs",
    "restful apis": "REST APIs",
    "graphql": "GraphQL",
    "fastapi": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "jira": "Jira",
    "agile": "Agile",
    "scrum": "Scrum",
    "communication": "Communication",
    "stakeholder management": "Stakeholder Management",
}


def canonicalize_skill(raw_skill: str) -> str:
    """Normalize whitespace, punctuation, and known variants into a canonical skill label."""
    cleaned = re.sub(r"\s+", " ", (raw_skill or "").strip())
    if not cleaned:
        return ""
    lookup = cleaned.lower().rstrip(".,;")
    if lookup in CANONICAL_SKILLS:
        return CANONICAL_SKILLS[lookup]
    # Preserve standard uppercase acronyms (SQL, ETL, SAS, etc.), otherwise title-case cleanly.
    if cleaned.isupper() and len(cleaned) <= 6:
        return cleaned
    return cleaned


def _parse_posting_datetime(raw_date: str | None) -> datetime | None:
    if not raw_date:
        return None
    text = raw_date.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC)
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d-%m-%Y"):
        try:
            return datetime.strptime(text[:10], fmt).replace(tzinfo=UTC)
        except ValueError:
            continue
    return None


def merge_batch_extractions(
    raw_postings_count: int,
    deduped_postings: list[JobPosting],
    batch_extractions: list[dict[str, Any]] | list[BatchExtraction],
    target_currency: str,
    now_utc: datetime | None = None,
) -> MarketMetrics:
    """Merge parallel batch annotations and compute verified demand, pay, and skill metrics."""
    reference_now = now_utc or datetime.now(UTC)

    parsed_batches: list[BatchExtraction] = []
    for item in batch_extractions:
        if isinstance(item, BatchExtraction):
            parsed_batches.append(item)
        else:
            parsed_batches.append(BatchExtraction.model_validate(item))

    annotations_by_id: dict[str, dict[str, Any]] = {}
    for batch in parsed_batches:
        for ann in batch.annotations:
            annotations_by_id[ann.posting_id] = ann.model_dump()

    relevant_postings: list[JobPosting] = []
    inferred_salary_overrides: dict[str, dict[str, Any]] = {}
    skill_counter: Counter[str] = Counter()
    employer_counter: Counter[str] = Counter()
    recent_7d = 0
    recent_30d = 0
    dated_count = 0

    for posting in deduped_postings:
        ann = annotations_by_id.get(posting.posting_id)
        # If no annotation exists (e.g. a batch was skipped), default to relevant so we don't drop valid postings silently.
        is_relevant = ann.get("is_relevant", True) if ann is not None else True
        if not is_relevant:
            continue

        relevant_postings.append(posting)

        company = (posting.company or "").strip()
        if company and company.lower() not in {"unknown", "n/a", "confidential", "not disclosed"}:
            employer_counter[company] += 1

        created_dt = _parse_posting_datetime(posting.created_at)
        if created_dt is not None:
            dated_count += 1
            age = reference_now - created_dt
            if age <= timedelta(days=7):
                recent_7d += 1
            if age <= timedelta(days=30):
                recent_30d += 1

        if ann is not None:
            # Count each canonicalized skill AT MOST ONCE per posting.
            unique_skills_for_posting: set[str] = set()
            for raw_skill in ann.get("skills", []):
                canon = canonicalize_skill(raw_skill)
                if canon:
                    unique_skills_for_posting.add(canon)
            for skill in unique_skills_for_posting:
                skill_counter[skill] += 1

            if ann.get("inferred_salary_min") is not None or ann.get("inferred_salary_max") is not None:
                inferred_salary_overrides[posting.posting_id] = ann

    relevant_count = len(relevant_postings)
    comp_stats = compute_compensation_stats(
        relevant_postings,
        target_currency=target_currency,
        inferred_overrides=inferred_salary_overrides,
    )

    top_employers = [
        EmployerStat(company=name, posting_count=count)
        for name, count in employer_counter.most_common(10)
    ]

    top_skills = [
        SkillStat(
            skill=name,
            posting_count=count,
            share_pct=round((count / relevant_count) * 100.0, 1) if relevant_count > 0 else 0.0,
        )
        for name, count in skill_counter.most_common(15)
    ]

    return MarketMetrics(
        raw_postings_count=raw_postings_count,
        deduped_postings_count=len(deduped_postings),
        relevant_postings_count=relevant_count,
        recent_7d_count=recent_7d,
        recent_30d_count=recent_30d,
        dated_postings_count=dated_count,
        top_employers=top_employers,
        compensation=comp_stats,
        top_skills=top_skills,
        batches_processed=len(parsed_batches),
    )
