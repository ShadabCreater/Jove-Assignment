"""Market analysis helpers for compensation normalization and batch aggregation."""

from .merger import CANONICAL_SKILLS, canonicalize_skill, merge_batch_extractions
from .salary import compute_compensation_stats, normalize_salary_to_annual

__all__ = [
    "CANONICAL_SKILLS",
    "canonicalize_skill",
    "compute_compensation_stats",
    "merge_batch_extractions",
    "normalize_salary_to_annual",
]
