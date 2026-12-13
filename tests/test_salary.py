"""Unit tests for salary normalization, period inference, and quantile statistics."""

from __future__ import annotations

from talent_scout.analysis.salary import (
    compute_compensation_stats,
    normalize_salary_to_annual,
)
from talent_scout.schemas import JobPosting


def test_normalize_hourly_and_monthly_to_annual():
    hourly_annual, _ = normalize_salary_to_annual(
        50, 60, "USD", "hourly", target_currency="USD", country_code="us"
    )
    # midpoint 55 * 2080 = 114,400
    assert hourly_annual == 114400.0

    monthly_annual, _ = normalize_salary_to_annual(
        100_000, 120_000, "INR", "monthly", target_currency="INR", country_code="in"
    )
    # midpoint 110,000 * 12 = 1,320,000
    assert monthly_annual == 1320000.0


def test_infer_period_when_unknown_and_inverted_bounds():
    inferred_hourly, note = normalize_salary_to_annual(
        60, 40, "USD", "unknown", target_currency="USD", country_code="us"
    )
    # Inverted bounds handled -> midpoint 50 * 2080 = 104,000
    assert inferred_hourly == 104000.0
    assert note and "hourly" in note.lower()


def test_compute_compensation_stats_distribution_and_missing_pay():
    postings = [
        JobPosting(
            posting_id="1",
            title="Data Analyst",
            salary_min=80_000,
            salary_max=100_000,
            salary_currency="USD",
            salary_period="annual",
        ),
        JobPosting(
            posting_id="2",
            title="Data Analyst",
            salary_min=50,
            salary_max=60,
            salary_currency="USD",
            salary_period="hourly",
        ),  # 114,400
        JobPosting(
            posting_id="3",
            title="Data Analyst",
            salary_min=120_000,
            salary_max=140_000,
            salary_currency="USD",
            salary_period="annual",
        ),  # 130,000
        JobPosting(
            posting_id="4",
            title="Data Analyst",
            salary_min=140_000,
            salary_max=160_000,
            salary_currency="USD",
            salary_period="annual",
        ),  # 150,000
        JobPosting(posting_id="5", title="Data Analyst"),  # missing salary
    ]
    stats = compute_compensation_stats(postings, target_currency="USD")
    assert stats.disclosed_count == 4
    assert stats.total_relevant_postings == 5
    assert stats.disclosure_share_pct == 80.0
    assert stats.min_pay == 90000.0
    assert stats.max_pay == 150000.0
    # Sorted: [90000, 114400, 130000, 150000] -> median = (114400 + 130000)/2 = 122200
    assert stats.median_pay == 122200.0
    assert stats.p25_pay is not None and stats.p75_pay is not None
    assert stats.p25_pay < stats.median_pay < stats.p75_pay


def test_compute_compensation_stats_zero_disclosures():
    postings = [
        JobPosting(posting_id="1", title="Data Analyst"),
        JobPosting(posting_id="2", title="Data Analyst", salary_min=-500),
    ]
    stats = compute_compensation_stats(postings, target_currency="INR")
    assert stats.disclosed_count == 0
    assert stats.median_pay is None
    assert stats.disclosure_share_pct == 0.0
    assert stats.excluded_or_unparsed_count == 1
