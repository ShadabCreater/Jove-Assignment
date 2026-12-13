"""LangChain tools for fetching and deduplicating real job postings."""

from .jobs_api import build_search_jobs_tool, deduplicate_postings, search_jobs

__all__ = ["build_search_jobs_tool", "deduplicate_postings", "search_jobs"]
