"""Unit tests for canonical skill merging, once-per-posting counting, and metrics aggregation."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from talent_scout.analysis.merger import canonicalize_skill, merge_batch_extractions
from talent_scout.schemas import BatchExtraction, BatchPostingAnnotation, JobPosting


def test_canonicalize_skill_merges_variants():
    assert canonicalize_skill("Postgres") == "PostgreSQL"
    assert canonicalize_skill("postgresql") == "PostgreSQL"
    assert canonicalize_skill("PowerBI") == "Power BI"
    assert canonicalize_skill("MS Excel") == "Microsoft Excel"
    assert canonicalize_skill("k8s") == "Kubernetes"


def test_merge_counts_each_skill_once_per_posting_and_filters_irrelevant():
    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    recent = (now - timedelta(days=3)).isoformat()
    older = (now - timedelta(days=20)).isoformat()

    postings = [
        JobPosting(
            posting_id="p1",
            title="Data Analyst",
            company="Acme Corp",
            created_at=recent,
            salary_min=1_000_000,
            salary_max=1_200_000,
            salary_currency="INR",
            salary_period="annual",
        ),
        JobPosting(
            posting_id="p2",
            title="BI Analyst",
            company="Acme Corp",
            created_at=older,
        ),
        JobPosting(
            posting_id="p3",
            title="Truck Driver",  # irrelevant!
            company="Logistics Ltd",
            created_at=recent,
        ),
    ]

    batch = BatchExtraction(
        batch_index=0,
        annotations=[
            BatchPostingAnnotation(
                posting_id="p1",
                is_relevant=True,
                skills=["Postgres", "PostgreSQL", "Python", "PowerBI"],
            ),
            BatchPostingAnnotation(
                posting_id="p2",
                is_relevant=True,
                skills=["postgresql", "SQL", "Power BI"],
                inferred_salary_min=80_000,
                inferred_salary_max=100_000,
                inferred_salary_currency="INR",
                inferred_salary_period="monthly",
            ),
            BatchPostingAnnotation(
                posting_id="p3",
                is_relevant=False,
                relevance_reason="Unrelated role",
                skills=["Driving"],
            ),
        ],
    )

    metrics = merge_batch_extractions(
        raw_postings_count=4,
        deduped_postings=postings,
        batch_extractions=[batch],
        target_currency="INR",
        now_utc=now,
    )

    assert metrics.relevant_postings_count == 2
    assert metrics.recent_7d_count == 1
    assert metrics.recent_30d_count == 2
    assert metrics.top_employers[0].company == "Acme Corp"
    assert metrics.top_employers[0].posting_count == 2

    skill_map = {s.skill: s.posting_count for s in metrics.top_skills}
    # p1 had both "Postgres" and "PostgreSQL", p2 had "postgresql" -> count must be 2, not 3!
    assert skill_map["PostgreSQL"] == 2
    assert skill_map["Power BI"] == 2
    assert "Driving" not in skill_map
    assert metrics.compensation.disclosed_count == 2
