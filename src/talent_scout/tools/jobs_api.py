"""Real jobs API integration exposed as a LangChain @tool with retries and deduplication."""

from __future__ import annotations

import html
import json
import logging
import re
import time
from collections.abc import Callable
from typing import Any

import httpx
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from talent_scout.analysis.salary import default_currency_for_country
from talent_scout.config import Settings, get_settings
from talent_scout.schemas import JobPosting

logger = logging.getLogger(__name__)

ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"
REMOTIVE_API_URL = "https://remotive.com/api/remote-jobs"
ARBEITNOW_API_URL = "https://www.arbeitnow.com/api/job-board-api"
THE_MUSE_API_URL = "https://www.themuse.com/api/public/jobs"

SUPPORTED_ADZUNA_COUNTRIES = {
    "at", "au", "be", "br", "ca", "ch", "de", "es", "fr", "gb",
    "in", "it", "mx", "nl", "nz", "pl", "ru", "sg", "us", "za",
}

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def clean_html_text(raw: str | None) -> str:
    """Strip HTML tags and normalize whitespace from API text snippets."""
    if not raw:
        return ""
    unescaped = html.unescape(raw)
    stripped = _HTML_TAG_RE.sub(" ", unescaped)
    return _WS_RE.sub(" ", stripped).strip()


def _normalize_key_part(value: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (value or "").lower()).strip()


def deduplicate_postings(postings: list[JobPosting]) -> list[JobPosting]:
    """Deduplicate job postings by ID, URL, or normalized (title, company, location)."""
    seen_ids: set[tuple[str, str]] = set()
    seen_urls: set[str] = set()
    seen_fingerprints: dict[tuple[str, str, str], int] = {}
    unique: list[JobPosting] = []

    for posting in postings:
        id_key = (posting.source, posting.posting_id)
        url_key = (posting.url or "").strip().lower()
        fp = (
            _normalize_key_part(posting.title),
            _normalize_key_part(posting.company),
            _normalize_key_part(posting.location),
        )

        if id_key in seen_ids:
            continue
        if url_key and url_key in seen_urls:
            continue
        if fp[0] and fp in seen_fingerprints:
            existing_idx = seen_fingerprints[fp]
            existing = unique[existing_idx]
            # Upgrade existing entry if the new duplicate carries salary info missing from the first.
            if existing.salary_min is None and posting.salary_min is not None:
                unique[existing_idx] = posting
            continue

        seen_ids.add(id_key)
        if url_key:
            seen_urls.add(url_key)
        if fp[0]:
            seen_fingerprints[fp] = len(unique)
        unique.append(posting)

    return unique


def _request_with_retries(
    client: httpx.Client,
    url: str,
    params: dict[str, Any] | None = None,
    max_attempts: int = 3,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> httpx.Response:
    """Perform GET request with bounded exponential backoff on 429/5xx/timeouts."""
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            response = client.get(url, params=params)
            if response.status_code in {429, 500, 502, 503, 504} and attempt < max_attempts:
                retry_after = response.headers.get("Retry-After")
                delay = float(retry_after) if retry_after and retry_after.isdigit() else 0.75 * attempt
                logger.warning(
                    "Transient HTTP %s from %s; retrying in %.2fs (attempt %d/%d).",
                    response.status_code,
                    url,
                    delay,
                    attempt,
                    max_attempts,
                )
                sleep_fn(min(delay, 5.0))
                continue
            return response
        except (httpx.TimeoutException, httpx.ConnectError) as exc:
            last_exc = exc
            if attempt < max_attempts:
                delay = 0.75 * attempt
                logger.warning(
                    "Network error calling %s (%s); retrying in %.2fs (attempt %d/%d).",
                    url,
                    exc,
                    delay,
                    attempt,
                    max_attempts,
                )
                sleep_fn(delay)
                continue
            raise

    assert last_exc is not None
    raise last_exc


def _parse_adzuna_results(
    payload: dict[str, Any], country_code: str
) -> tuple[int, list[JobPosting]]:
    total_available = int(payload.get("count") or 0)
    currency = default_currency_for_country(country_code)
    postings: list[JobPosting] = []

    for idx, item in enumerate(payload.get("results") or []):
        if not isinstance(item, dict):
            continue
        raw_id = str(item.get("id") or f"adzuna-{idx}")
        company_obj = item.get("company") or {}
        location_obj = item.get("location") or {}
        company_name = (
            company_obj.get("display_name")
            if isinstance(company_obj, dict)
            else str(company_obj)
        ) or "Unknown"
        location_name = (
            location_obj.get("display_name")
            if isinstance(location_obj, dict)
            else str(location_obj)
        ) or country_code.upper()

        s_min = item.get("salary_min")
        s_max = item.get("salary_max")
        predicted_raw = item.get("salary_is_predicted")
        is_predicted = str(predicted_raw).lower() in {"1", "true", "yes"}

        contract = item.get("contract_time") or item.get("contract_type")
        postings.append(
            JobPosting(
                posting_id=raw_id,
                title=clean_html_text(item.get("title")) or "Untitled Role",
                company=clean_html_text(company_name) or "Unknown",
                location=clean_html_text(location_name) or country_code.upper(),
                country_code=country_code,
                created_at=item.get("created"),
                salary_min=float(s_min) if s_min is not None else None,
                salary_max=float(s_max) if s_max is not None else None,
                salary_currency=currency if (s_min is not None or s_max is not None) else None,
                salary_period="annual" if (s_min is not None or s_max is not None) else "unknown",
                salary_is_predicted=is_predicted,
                contract_type=str(contract) if contract else None,
                description=clean_html_text(item.get("description"))[:1500],
                url=item.get("redirect_url"),
                source="adzuna",
            )
        )
    return total_available, postings


def fetch_adzuna_jobs(
    query: str,
    location: str | None,
    country_code: str,
    page: int,
    results_per_page: int,
    max_days_old: int | None,
    settings: Settings,
    http_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Query the Adzuna Jobs API and normalize results."""
    country = (country_code or "us").strip().lower()
    if country not in SUPPORTED_ADZUNA_COUNTRIES:
        return {
            "ok": False,
            "source": "adzuna",
            "error": f"Country code '{country}' is not supported by Adzuna.",
            "total_available": 0,
            "postings": [],
        }

    url = f"{ADZUNA_BASE_URL}/{country}/search/{max(1, page)}"
    params: dict[str, Any] = {
        "app_id": settings.adzuna_app_id,
        "app_key": settings.adzuna_app_key,
        "what": query.strip(),
        "results_per_page": min(max(1, results_per_page), 50),
        "content-type": "application/json",
    }
    if location and location.strip() and location.strip().lower() not in {"remote", "anywhere"}:
        params["where"] = location.strip()
    if max_days_old is not None and max_days_old > 0:
        params["max_days_old"] = int(max_days_old)

    owns_client = http_client is None
    client = http_client or httpx.Client(timeout=15.0)
    try:
        response = _request_with_retries(client, url, params=params)
        if response.status_code in {401, 403}:
            return {
                "ok": False,
                "source": "adzuna",
                "error": f"Adzuna authentication failed (HTTP {response.status_code}). Check ADZUNA_APP_ID / ADZUNA_APP_KEY.",
                "total_available": 0,
                "postings": [],
            }
        if response.status_code >= 400:
            return {
                "ok": False,
                "source": "adzuna",
                "error": f"Adzuna API returned HTTP {response.status_code}: {response.text[:250]}",
                "total_available": 0,
                "postings": [],
            }

        payload = response.json()
        total_available, postings = _parse_adzuna_results(payload, country)
        return {
            "ok": True,
            "source": "adzuna",
            "total_available": total_available,
            "fetched_count": len(postings),
            "postings": [p.model_dump() for p in postings],
        }
    except Exception as exc:
        return {
            "ok": False,
            "source": "adzuna",
            "error": f"Adzuna request error: {exc}",
            "total_available": 0,
            "postings": [],
        }
    finally:
        if owns_client:
            client.close()


def fetch_public_fallback_jobs(
    query: str,
    location: str | None,
    country_code: str,
    results_per_page: int,
    http_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Best-effort keyless public fallback (The Muse + Remotive) when Adzuna is unavailable."""
    owns_client = http_client is None
    client = http_client or httpx.Client(timeout=15.0)
    postings: list[JobPosting] = []
    errors: list[str] = []
    query_tokens = [tok for tok in re.split(r"\s+", query.lower()) if len(tok) > 1]
    loc_lower = (location or "").strip().lower()

    try:
        # 1) The Muse public jobs API (requires no key)
        try:
            muse_params: dict[str, Any] = {"page": 1}
            if location and location.strip():
                muse_params["location"] = location.strip()
            resp = _request_with_retries(client, THE_MUSE_API_URL, params=muse_params, max_attempts=2)
            if resp.status_code == 200:
                data = resp.json()
                for item in (data.get("results") or [])[:50]:
                    title = clean_html_text(item.get("name"))
                    if query_tokens and not any(tok in title.lower() for tok in query_tokens):
                        continue
                    locs = item.get("locations") or []
                    loc_str = ", ".join(
                        loc.get("name", "") for loc in locs if isinstance(loc, dict)
                    ) or (location or "Unspecified")
                    company_obj = item.get("company") or {}
                    postings.append(
                        JobPosting(
                            posting_id=f"muse-{item.get('id')}",
                            title=title or "Untitled Role",
                            company=company_obj.get("name", "Unknown")
                            if isinstance(company_obj, dict)
                            else "Unknown",
                            location=loc_str,
                            country_code=country_code,
                            created_at=item.get("publication_date"),
                            description=clean_html_text(item.get("contents"))[:1500],
                            url=(item.get("refs") or {}).get("landing_page"),
                            source="themuse_fallback",
                        )
                    )
            else:
                errors.append(f"The Muse HTTP {resp.status_code}")
        except Exception as exc:
            errors.append(f"The Muse error: {exc}")

        # 2) Remotive public API (strong for remote tech/data roles, no key)
        if len(postings) < results_per_page:
            try:
                resp = _request_with_retries(
                    client,
                    REMOTIVE_API_URL,
                    params={"search": query.strip(), "limit": min(results_per_page, 50)},
                    max_attempts=2,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    for item in data.get("jobs") or []:
                        cand_loc = clean_html_text(item.get("candidate_required_location")) or "Remote"
                        if loc_lower and loc_lower not in {"remote", "anywhere"}:
                            # Keep worldwide remote postings plus explicit location matches
                            if (
                                loc_lower not in cand_loc.lower()
                                and "worldwide" not in cand_loc.lower()
                                and "anywhere" not in cand_loc.lower()
                            ):
                                continue
                        postings.append(
                            JobPosting(
                                posting_id=f"remotive-{item.get('id')}",
                                title=clean_html_text(item.get("title")) or "Untitled Role",
                                company=clean_html_text(item.get("company_name")) or "Unknown",
                                location=cand_loc,
                                country_code=country_code,
                                created_at=item.get("publication_date"),
                                contract_type=item.get("job_type"),
                                description=clean_html_text(item.get("description"))[:1500],
                                url=item.get("url"),
                                source="remotive_fallback",
                            )
                        )
                else:
                    errors.append(f"Remotive HTTP {resp.status_code}")
            except Exception as exc:
                errors.append(f"Remotive error: {exc}")

        deduped = deduplicate_postings(postings)[:results_per_page]
        if deduped:
            return {
                "ok": True,
                "source": "public_fallback",
                "warning": (
                    "Adzuna credentials not configured; used keyless public fallback APIs "
                    "(The Muse / Remotive), which have narrower local and salary coverage."
                ),
                "total_available": len(deduped),
                "fetched_count": len(deduped),
                "postings": [p.model_dump() for p in deduped],
            }

        return {
            "ok": False,
            "source": "public_fallback",
            "error": (
                "Adzuna credentials are not set and public fallback returned 0 matching postings. "
                + ("; ".join(errors) if errors else "")
            ).strip(),
            "total_available": 0,
            "postings": [],
        }
    finally:
        if owns_client:
            client.close()


class SearchJobsInput(BaseModel):
    """Input schema for the LangChain `search_jobs` tool."""

    query: str = Field(..., description="Job title search string, e.g. 'Data Analyst'")
    location: str | None = Field(
        default=None, description="City, state, or region, e.g. 'Bangalore' or 'Austin, Texas'"
    )
    country_code: str = Field(
        default="us",
        description="2-letter country code for the jobs API: 'in', 'us', 'gb', 'ca', 'au', etc.",
    )
    page: int = Field(default=1, ge=1, le=10, description="1-based page number to fetch")
    results_per_page: int = Field(
        default=50, ge=5, le=50, description="Postings per page (max 50)"
    )
    max_days_old: int | None = Field(
        default=30, ge=1, le=180, description="Only fetch postings created within N days"
    )


def execute_search_jobs(
    query: str,
    location: str | None = None,
    country_code: str = "us",
    page: int = 1,
    results_per_page: int = 50,
    max_days_old: int | None = 30,
    settings: Settings | None = None,
    http_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Execute job search using Adzuna (primary) or optional keyless public fallback."""
    cfg = settings or get_settings()
    if cfg.has_adzuna_credentials():
        res = fetch_adzuna_jobs(
            query=query,
            location=location,
            country_code=country_code,
            page=page,
            results_per_page=results_per_page,
            max_days_old=max_days_old,
            settings=cfg,
            http_client=http_client,
        )
        if res.get("ok"):
            return res
        if cfg.allow_public_fallback_jobs and page == 1:
            fallback = fetch_public_fallback_jobs(
                query=query,
                location=location,
                country_code=country_code,
                results_per_page=results_per_page,
                http_client=http_client,
            )
            if fallback.get("ok"):
                fallback["warning"] = (
                    f"Primary Adzuna call failed ({res.get('error')}); fell back to public job APIs."
                )
                return fallback
        return res

    if cfg.allow_public_fallback_jobs:
        return fetch_public_fallback_jobs(
            query=query,
            location=location,
            country_code=country_code,
            results_per_page=results_per_page,
            http_client=http_client,
        )

    return {
        "ok": False,
        "source": "adzuna",
        "error": (
            "ADZUNA_APP_ID and ADZUNA_APP_KEY are missing in .env and public fallback is disabled."
        ),
        "total_available": 0,
        "postings": [],
    }


@tool("search_jobs", args_schema=SearchJobsInput)
def search_jobs(
    query: str,
    location: str | None = None,
    country_code: str = "us",
    page: int = 1,
    results_per_page: int = 50,
    max_days_old: int | None = 30,
) -> str:
    """Search real public job postings by title, location, country code, and recency window."""
    result = execute_search_jobs(
        query=query,
        location=location,
        country_code=country_code,
        page=page,
        results_per_page=results_per_page,
        max_days_old=max_days_old,
    )
    return json.dumps(result)


def build_search_jobs_tool(
    settings: Settings | None = None,
    http_client: httpx.Client | None = None,
):
    """Build a dependency-injected `search_jobs` LangChain tool (useful for isolated tests)."""

    @tool("search_jobs", args_schema=SearchJobsInput)
    def _bound_search_jobs(
        query: str,
        location: str | None = None,
        country_code: str = "us",
        page: int = 1,
        results_per_page: int = 50,
        max_days_old: int | None = 30,
    ) -> str:
        """Search real public job postings by title, location, country code, and recency window."""
        result = execute_search_jobs(
            query=query,
            location=location,
            country_code=country_code,
            page=page,
            results_per_page=results_per_page,
            max_days_old=max_days_old,
            settings=settings,
            http_client=http_client,
        )
        return json.dumps(result)

    return _bound_search_jobs
