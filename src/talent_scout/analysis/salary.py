"""Compensation normalization, currency alignment, and distribution statistics."""

from __future__ import annotations

import math
from collections.abc import Iterable

from talent_scout.schemas import CompensationStats, JobPosting, SalaryPeriod

# Reference FX conversion rates to USD (used when postings mix currencies).
# Transparently documented in compensation notes whenever cross-currency conversion occurs.
FX_TO_USD: dict[str, float] = {
    "USD": 1.0,
    "INR": 0.0118,  # ~84.7 INR = 1 USD
    "GBP": 1.27,
    "EUR": 1.08,
    "CAD": 0.72,
    "AUD": 0.65,
    "SGD": 0.75,
}

COUNTRY_DEFAULT_CURRENCY: dict[str, str] = {
    "in": "INR",
    "us": "USD",
    "gb": "GBP",
    "ca": "CAD",
    "au": "AUD",
    "sg": "SGD",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
}


def default_currency_for_country(country_code: str) -> str:
    """Return standard currency ISO code for a 2-letter country code."""
    return COUNTRY_DEFAULT_CURRENCY.get((country_code or "us").strip().lower(), "USD")


def infer_salary_period(
    salary_min: float | None,
    salary_max: float | None,
    currency: str,
    explicit_period: SalaryPeriod | None,
) -> tuple[SalaryPeriod, str | None]:
    """Infer pay period conservatively when an API omits explicit period metadata."""
    if explicit_period and explicit_period != "unknown":
        return explicit_period, None

    values = [v for v in (salary_min, salary_max) if v is not None and v > 0]
    if not values:
        return "unknown", None

    avg = sum(values) / len(values)
    curr = (currency or "USD").upper()

    if curr == "INR":
        # Indian salaries under 200k are almost always monthly or hourly/stipend unless clearly >=200k LPA.
        if avg < 1500:
            return "hourly", "Inferred hourly INR pay for values < 1,500."
        if avg < 200_000:
            return "monthly", "Inferred monthly INR pay for values between 1,500 and 200,000."
        return "annual", None

    # USD / GBP / EUR / CAD / AUD heuristics
    if avg <= 250:
        return "hourly", f"Inferred hourly {curr} rate for values <= 250."
    if avg <= 1500:
        return "daily", f"Inferred daily {curr} rate for values between 250 and 1,500."
    if avg <= 12_000:
        return "monthly", f"Inferred monthly {curr} pay for values between 1,500 and 12,000."
    return "annual", None


def convert_currency(amount: float, from_currency: str, to_currency: str) -> float | None:
    """Convert numeric amount between supported currencies."""
    src = (from_currency or "").upper().strip()
    dst = (to_currency or "").upper().strip()
    if src == dst:
        return amount
    if src not in FX_TO_USD or dst not in FX_TO_USD:
        return None
    usd_val = amount * FX_TO_USD[src]
    return usd_val / FX_TO_USD[dst]


def normalize_salary_to_annual(
    salary_min: float | None,
    salary_max: float | None,
    source_currency: str | None,
    source_period: SalaryPeriod | None,
    target_currency: str,
    country_code: str = "us",
) -> tuple[float | None, str | None]:
    """Normalize a posting's salary bounds to an annual midpoint in `target_currency`."""
    valid_bounds = [
        v for v in (salary_min, salary_max) if v is not None and math.isfinite(v) and v > 0
    ]
    if not valid_bounds:
        return None, None

    if len(valid_bounds) == 2 and valid_bounds[0] > valid_bounds[1]:
        valid_bounds = [valid_bounds[1], valid_bounds[0]]

    midpoint = sum(valid_bounds) / len(valid_bounds)
    curr = (source_currency or default_currency_for_country(country_code)).upper().strip()

    period, inference_note = infer_salary_period(
        valid_bounds[0],
        valid_bounds[-1],
        curr,
        source_period,
    )
    if period == "unknown":
        return None, "Could not determine pay period."

    multiplier = {
        "annual": 1.0,
        "monthly": 12.0,
        "daily": 260.0,
        "hourly": 2080.0,
    }[period]

    annual_in_source = midpoint * multiplier
    converted = convert_currency(annual_in_source, curr, target_currency)
    if converted is None:
        return None, f"Unsupported currency conversion from {curr} to {target_currency}."

    note = inference_note
    if curr != target_currency.upper():
        fx_note = f"Converted {curr} to {target_currency.upper()} using reference FX rates."
        note = f"{note} {fx_note}".strip() if note else fx_note

    return round(converted, 2), note


def _percentile(sorted_values: list[float], p: float) -> float:
    """Compute linear-interpolated percentile p in [0, 100] on sorted non-empty list."""
    if len(sorted_values) == 1:
        return round(sorted_values[0], 2)
    rank = (p / 100.0) * (len(sorted_values) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return round(sorted_values[low], 2)
    weight = rank - low
    val = sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight
    return round(val, 2)


def compute_compensation_stats(
    postings: Iterable[JobPosting],
    target_currency: str,
    inferred_overrides: dict[str, dict] | None = None,
) -> CompensationStats:
    """Compute normalized annual pay distribution (min, P25, median, P75, max) and disclosure %."""
    posting_list = list(postings)
    total = len(posting_list)
    overrides = inferred_overrides or {}
    target = (target_currency or "USD").upper().strip()

    annual_midpoints: list[float] = []
    notes_seen: set[str] = set()
    excluded = 0
    predicted_count = 0

    for posting in posting_list:
        s_min = posting.salary_min
        s_max = posting.salary_max
        s_curr = posting.salary_currency
        s_period = posting.salary_period

        if (s_min is None and s_max is None) and posting.posting_id in overrides:
            ov = overrides[posting.posting_id]
            s_min = ov.get("inferred_salary_min")
            s_max = ov.get("inferred_salary_max")
            s_curr = ov.get("inferred_salary_currency") or s_curr
            s_period = ov.get("inferred_salary_period") or s_period

        if s_min is None and s_max is None:
            continue

        if posting.salary_is_predicted:
            predicted_count += 1

        normalized, note = normalize_salary_to_annual(
            salary_min=s_min,
            salary_max=s_max,
            source_currency=s_curr,
            source_period=s_period,
            target_currency=target,
            country_code=posting.country_code,
        )
        if normalized is None:
            excluded += 1
            if note:
                notes_seen.add(note)
            continue

        annual_midpoints.append(normalized)
        if note:
            notes_seen.add(note)

    if predicted_count > 0:
        notes_seen.add(
            f"{predicted_count} posting(s) used API-estimated (`salary_is_predicted`) compensation rather than employer-stated pay."
        )

    disclosed = len(annual_midpoints)
    disclosure_pct = round((disclosed / total) * 100.0, 1) if total > 0 else 0.0

    if disclosed == 0:
        notes_seen.add("No usable salary disclosures found across relevant postings.")
        return CompensationStats(
            currency=target,
            period="annual",
            disclosed_count=0,
            total_relevant_postings=total,
            disclosure_share_pct=0.0,
            excluded_or_unparsed_count=excluded,
            notes=sorted(notes_seen),
        )

    annual_midpoints.sort()
    return CompensationStats(
        currency=target,
        period="annual",
        disclosed_count=disclosed,
        total_relevant_postings=total,
        disclosure_share_pct=disclosure_pct,
        min_pay=round(annual_midpoints[0], 2),
        p25_pay=_percentile(annual_midpoints, 25.0),
        median_pay=_percentile(annual_midpoints, 50.0),
        p75_pay=_percentile(annual_midpoints, 75.0),
        max_pay=round(annual_midpoints[-1], 2),
        excluded_or_unparsed_count=excluded,
        notes=sorted(notes_seen),
    )
