"""Pydantic schemas for requests, planning, jobs, batch analysis, and final brief."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

WorkMode = Literal["remote", "hybrid", "onsite", "any"]
SalaryPeriod = Literal["annual", "monthly", "hourly", "daily", "unknown"]
ConfidenceLevel = Literal["High", "Medium", "Low"]
HiringOutlookLabel = Literal["Favourable", "Competitive", "Hard to fill"]


def _normalize_work_mode(value: Any) -> str | None:
    """Normalize flexible LLM/user work_mode strings into canonical WorkMode literals."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text or text in {"none", "null", "n/a", "unspecified", "unknown"}:
        return None
    if re.search(r"\b(or|both|flex|flexible|any)\b", text) or "/" in text:
        return "any"
    if "remote" in text or "wfh" in text or "work from home" in text:
        return "remote"
    if "hybrid" in text:
        return "hybrid"
    if "on-site" in text or "onsite" in text or "on site" in text or "office" in text:
        return "onsite"
    return "any"


class HiringRequest(BaseModel):
    """Input hiring request supplied by the user."""

    raw_query: str = Field(..., min_length=1, description="Original hiring request text")
    role: str | None = Field(default=None, description="Target job role/title")
    location: str | None = Field(default=None, description="Target city, state, or country")
    seniority: str | None = Field(default=None, description="Optional seniority level")
    work_mode: WorkMode | None = Field(default=None, description="Remote, hybrid, or onsite")
    currency: str | None = Field(default=None, description="Preferred salary currency ISO code")

    @field_validator("work_mode", mode="before")
    @classmethod
    def normalize_work_mode(cls, value: Any) -> str | None:
        return _normalize_work_mode(value)


class ClarificationAssessment(BaseModel):
    """LLM assessment of whether the hiring request is clear enough to plan a search."""

    is_clear: bool = Field(
        ...,
        description="True if role and target geography are specific enough to gather accurate market data.",
    )
    ambiguity_reasons: list[str] = Field(
        default_factory=list,
        description="Specific gaps or ambiguities in the request.",
    )
    questions: list[str] = Field(
        default_factory=list,
        description="1 to 3 targeted clarifying questions if is_clear is False; empty if True.",
    )
    role: str | None = Field(default=None, description="Normalized role title if known.")
    location: str | None = Field(default=None, description="Normalized location if known.")
    country_code: str = Field(
        default="us",
        description="2-letter Adzuna/ISO country code (e.g. 'in', 'us', 'gb', 'ca', 'au').",
    )
    seniority: str | None = Field(default=None)
    work_mode: WorkMode | None = Field(default=None)
    currency: str | None = Field(
        default=None,
        description="3-letter currency code inferred from location or request (e.g. INR, USD, GBP).",
    )

    @field_validator("questions")
    @classmethod
    def cap_questions(cls, value: list[str]) -> list[str]:
        cleaned = [q.strip() for q in value if q and q.strip()]
        return cleaned[:3]

    @field_validator("country_code")
    @classmethod
    def normalize_country(cls, value: str) -> str:
        code = (value or "us").strip().lower()
        return code[:2] if len(code) >= 2 else "us"

    @field_validator("work_mode", mode="before")
    @classmethod
    def normalize_work_mode(cls, value: Any) -> str | None:
        return _normalize_work_mode(value)


class ClarificationMerge(BaseModel):
    """Structured merge of user clarifying answers into the hiring request."""

    role: str = Field(..., description="Resolved job role/title.")
    location: str = Field(..., description="Resolved target location.")
    country_code: str = Field(default="us", description="2-letter country code.")
    seniority: str | None = Field(default=None)
    work_mode: WorkMode | None = Field(default=None)
    currency: str | None = Field(default=None)
    answer_was_vague: bool = Field(
        default=False,
        description="True if the user's answer remained vague and required sensible defaults.",
    )
    assumptions_made: list[str] = Field(
        default_factory=list,
        description="Explicit assumptions made when interpreting ambiguous or vague answers.",
    )

    @field_validator("work_mode", mode="before")
    @classmethod
    def normalize_work_mode(cls, value: Any) -> str | None:
        return _normalize_work_mode(value)


class SearchPlan(BaseModel):
    """Actionable search plan generated before tool calling."""

    title_variants: list[str] = Field(
        ...,
        min_length=1,
        max_length=4,
        description="1-4 concrete job title search strings to query.",
    )
    location: str = Field(..., description="Geographic query string (city, state, or country).")
    country_code: str = Field(default="us", description="2-letter country code for the jobs API.")
    date_range_days: int = Field(
        default=30,
        ge=7,
        le=180,
        description="Maximum posting age in days.",
    )
    target_postings: int = Field(
        default=60,
        ge=10,
        le=300,
        description="Target number of postings to gather.",
    )
    work_mode: str | None = Field(default=None)
    seniority: str | None = Field(default=None)
    rationale: str = Field(..., description="Why these title variants, location, and date window were chosen.")

    @field_validator("country_code")
    @classmethod
    def normalize_country(cls, value: str) -> str:
        code = (value or "us").strip().lower()
        return code[:2] if len(code) >= 2 else "us"


class JobPosting(BaseModel):
    """Normalized job posting record returned by any jobs API provider."""

    posting_id: str
    title: str
    company: str = "Unknown"
    location: str = "Unknown"
    country_code: str = "us"
    created_at: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_currency: str | None = None
    salary_period: SalaryPeriod = "unknown"
    salary_is_predicted: bool = False
    contract_type: str | None = None
    description: str = ""
    url: str | None = None
    source: str = "adzuna"


class BatchPostingAnnotation(BaseModel):
    """LLM-extracted relevance, canonical skills, and optional salary clue for one posting."""

    posting_id: str
    is_relevant: bool = Field(
        ...,
        description="True if this posting matches the requested role/discipline; False if off-target.",
    )
    relevance_reason: str | None = Field(default=None)
    skills: list[str] = Field(
        default_factory=list,
        description="Unique skills requested by this posting (canonicalized, counted once per posting).",
    )
    inferred_salary_min: float | None = Field(
        default=None,
        description="Only fill if API salary was missing and description states numeric compensation.",
    )
    inferred_salary_max: float | None = Field(default=None)
    inferred_salary_currency: str | None = Field(default=None)
    inferred_salary_period: Literal["annual", "monthly", "hourly", "daily"] | None = Field(
        default=None
    )


class BatchExtraction(BaseModel):
    """Structured extraction output for a single parallel batch of postings."""

    batch_index: int
    annotations: list[BatchPostingAnnotation] = Field(default_factory=list)
    batch_observations: list[str] = Field(default_factory=list)


class SkillStat(BaseModel):
    """Aggregated skill frequency counted once per relevant posting."""

    skill: str
    posting_count: int
    share_pct: float


class EmployerStat(BaseModel):
    """Hiring employer posting count."""

    company: str
    posting_count: int


class CompensationStats(BaseModel):
    """Normalized compensation distribution across postings that disclose pay."""

    currency: str
    period: Literal["annual"] = "annual"
    disclosed_count: int
    total_relevant_postings: int
    disclosure_share_pct: float
    min_pay: float | None = None
    p25_pay: float | None = None
    median_pay: float | None = None
    p75_pay: float | None = None
    max_pay: float | None = None
    excluded_or_unparsed_count: int = 0
    notes: list[str] = Field(default_factory=list)


class MarketMetrics(BaseModel):
    """Deterministic metrics merged from all batches and raw postings."""

    raw_postings_count: int
    deduped_postings_count: int
    relevant_postings_count: int
    recent_7d_count: int
    recent_30d_count: int
    dated_postings_count: int
    top_employers: list[EmployerStat] = Field(default_factory=list)
    compensation: CompensationStats
    top_skills: list[SkillStat] = Field(default_factory=list)
    batches_processed: int = 0


class MarketInsight(BaseModel):
    """Single evidence-backed finding with calibrated confidence tag."""

    category: Literal["Demand", "Compensation", "Skills", "Market Dynamics"]
    finding: str
    confidence: ConfidenceLevel
    evidence_postings: int = Field(..., ge=0)
    confidence_rationale: str


class BriefRecommendations(BaseModel):
    """Actionable client recommendations for launching the job campaign."""

    suggested_job_title: str
    salary_band: str
    top_skills_to_lead: list[str] = Field(default_factory=list)
    sourcing_notes: str


class HiringOutlook(BaseModel):
    """Single market difficulty classification with one-line rationale."""

    rating: HiringOutlookLabel
    one_line_reason: str


class RunNotes(BaseModel):
    """Traceability and audit log for the brief."""

    questions_asked: list[str] = Field(default_factory=list)
    answers_given: list[str] = Field(default_factory=list)
    raw_postings_fetched: int
    deduped_postings: int
    relevant_postings_analysed: int
    search_retries_used: int
    batches_processed: int
    data_sources: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Final structured Talent Market Brief returned in JSON and rendered as Markdown."""

    role: str
    location: str
    generated_at: str
    summary: str = Field(..., description="2-3 concise sentences summarizing the market.")
    insights: list[MarketInsight] = Field(..., min_length=3)
    recommendations: BriefRecommendations
    hiring_outlook: HiringOutlook
    metrics: MarketMetrics
    run_notes: RunNotes
