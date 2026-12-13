"""Typed LangGraph state schema for the Talent Market Scout Agent."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict


class ScoutState(TypedDict):
    """Explicit graph state passed and mutated across LangGraph nodes.

    Every list annotated with `operator.add` acts as an append-only reducer so
    parallel `Send` branches and sequential steps safely contribute observations
    without overwriting each other.
    """

    # Identity & initial request parameters
    user_id: str
    raw_query: str
    role: str | None
    location: str | None
    country_code: str
    seniority: str | None
    work_mode: str | None
    currency: str

    # Step 2: Human-in-the-loop clarification
    is_clear: bool
    ambiguity_reasons: list[str]
    clarifying_questions: list[str]
    clarifying_answers: list[str]

    # Step 3: Search planning, optional plan approval, and tool-based fetching
    require_plan_approval: bool
    search_plan: dict | None
    postings: list[dict]
    raw_postings_count: int
    search_retry_count: int
    min_postings_threshold: int
    api_errors: Annotated[list[str], operator.add]
    data_sources_used: Annotated[list[str], operator.add]

    # Step 4: Parallel batch analysis & deterministic aggregation
    batch_extractions: Annotated[list[dict], operator.add]
    market_metrics: dict | None

    # Step 5: Audit trail & structured final deliverables
    assumptions: Annotated[list[str], operator.add]
    run_notes_log: Annotated[list[str], operator.add]
    brief_json: dict | None
    brief_markdown: str | None
