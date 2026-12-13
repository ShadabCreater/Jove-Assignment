"""Unit tests for the LangChain @tool jobs API integration, retries, and deduplication."""

from __future__ import annotations

import json

import httpx

from talent_scout.config import Settings
from talent_scout.schemas import JobPosting
from talent_scout.tools.jobs_api import build_search_jobs_tool, deduplicate_postings


def test_deduplicate_postings_prefers_salary_rich_duplicate():
    p1 = JobPosting(
        posting_id="1",
        title="Data Analyst",
        company="Beta Inc",
        location="Bangalore",
        url="https://example.com/job/1",
    )
    p2 = JobPosting(
        posting_id="2",
        title="Data Analyst!",
        company="Beta Inc.",
        location="Bangalore",
        url="https://example.com/job/2",
        salary_min=900_000,
        salary_max=1_200_000,
        salary_currency="INR",
        salary_period="annual",
    )
    deduped = deduplicate_postings([p1, p2])
    assert len(deduped) == 1
    assert deduped[0].salary_min == 900_000


def test_adzuna_tool_retries_429_and_parses_results():
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(429, headers={"Retry-After": "0"}, json={"error": "rate limited"})
        return httpx.Response(
            200,
            json={
                "count": 1,
                "results": [
                    {
                        "id": "az-101",
                        "title": "<strong>Data Analyst</strong>",
                        "company": {"display_name": "Joveo"},
                        "location": {"display_name": "Bangalore, Karnataka"},
                        "created": "2026-06-01T10:00:00Z",
                        "salary_min": 1000000,
                        "salary_max": 1400000,
                        "salary_is_predicted": "0",
                        "description": "<p>Need SQL and PostgreSQL skills.</p>",
                        "redirect_url": "https://adzuna.example/101",
                    }
                ],
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    cfg = Settings(adzuna_app_id="real-id", adzuna_app_key="real-key", allow_public_fallback_jobs=False)
    tool = build_search_jobs_tool(settings=cfg, http_client=client)

    raw_res = tool.invoke(
        {
            "query": "Data Analyst",
            "location": "Bangalore",
            "country_code": "in",
            "page": 1,
            "results_per_page": 25,
            "max_days_old": 30,
        }
    )
    parsed = json.loads(raw_res)
    assert attempts["count"] == 2
    assert parsed["ok"] is True
    assert parsed["source"] == "adzuna"
    assert len(parsed["postings"]) == 1
    assert parsed["postings"][0]["title"] == "Data Analyst"
    assert parsed["postings"][0]["salary_currency"] == "INR"


def test_adzuna_tool_handles_auth_error_gracefully():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"exception": "AUTH_FAIL"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    cfg = Settings(adzuna_app_id="bad-id", adzuna_app_key="bad-key", allow_public_fallback_jobs=False)
    tool = build_search_jobs_tool(settings=cfg, http_client=client)

    parsed = json.loads(
        tool.invoke({"query": "Data Analyst", "location": "Bangalore", "country_code": "in"})
    )
    assert parsed["ok"] is False
    assert "authentication failed" in parsed["error"].lower()
    assert parsed["postings"] == []
