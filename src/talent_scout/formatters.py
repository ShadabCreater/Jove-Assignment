"""Formatting utilities for rendering MarketBrief outputs as JSON and Markdown."""

from __future__ import annotations

import json
from pathlib import Path

from talent_scout.schemas import MarketBrief


def _fmt_money(amount: float | None, currency: str) -> str:
    if amount is None:
        return "N/A"
    return f"{currency} {amount:,.0f}"


def render_brief_markdown(brief: MarketBrief) -> str:
    """Render a MarketBrief Pydantic model into a client-ready Markdown document."""
    m = brief.metrics
    comp = m.compensation
    rec = brief.recommendations
    rn = brief.run_notes

    lines: list[str] = [
        f"# Talent Market Brief: {brief.role} — {brief.location}",
        "",
        f"**Generated:** {brief.generated_at}  ",
        f"**Hiring Outlook:** `{brief.hiring_outlook.rating}` — {brief.hiring_outlook.one_line_reason}",
        "",
        "## Executive Summary",
        "",
        brief.summary,
        "",
        "## Key Market Insights",
        "",
    ]

    for insight in brief.insights:
        lines.append(
            f"- **[{insight.category}] {insight.finding}**  \n"
            f"  *Confidence:* `{insight.confidence}` "
            f"({insight.evidence_postings} postings) — {insight.confidence_rationale}"
        )

    lines.extend(
        [
            "",
            "## Recommendations for Client Campaign",
            "",
            f"- **Suggested Job Title:** {rec.suggested_job_title}",
            f"- **Recommended Salary Band:** {rec.salary_band}",
            f"- **Top Skills to Lead JD:** {', '.join(rec.top_skills_to_lead) if rec.top_skills_to_lead else 'N/A'}",
            f"- **Sourcing Guidance:** {rec.sourcing_notes}",
            "",
            "## Market Snapshot (Verified Data)",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Relevant Postings Analysed | {m.relevant_postings_count} (from {m.deduped_postings_count} deduplicated / {m.raw_postings_count} raw) |",
            f"| Posted in Last 7 / 30 Days | {m.recent_7d_count} / {m.recent_30d_count} (across {m.dated_postings_count} dated postings) |",
            f"| Pay Disclosure Rate | {comp.disclosure_share_pct:.1f}% ({comp.disclosed_count} of {comp.total_relevant_postings}) |",
            f"| Annual Pay Range (Min – Max, {comp.currency}) | {_fmt_money(comp.min_pay, comp.currency)} – {_fmt_money(comp.max_pay, comp.currency)} |",
            f"| Middle 50% Annual Pay (P25 – P75) | {_fmt_money(comp.p25_pay, comp.currency)} – {_fmt_money(comp.p75_pay, comp.currency)} |",
            f"| Median Annual Pay (P50) | {_fmt_money(comp.median_pay, comp.currency)} |",
            "",
        ]
    )

    if m.top_employers:
        lines.extend(["### Top Hiring Employers", ""])
        for emp in m.top_employers[:7]:
            lines.append(f"- **{emp.company}:** {emp.posting_count} posting(s)")
        lines.append("")

    if m.top_skills:
        lines.extend(["### Most-Requested Skills (Counted Once Per Posting)", ""])
        lines.extend(["| Skill | Postings | Share |", "|---|---|---|"])
        for sk in m.top_skills[:12]:
            lines.append(f"| {sk.skill} | {sk.posting_count} | {sk.share_pct:.1f}% |")
        lines.append("")

    lines.extend(["## Run Notes & Traceability", ""])
    lines.append(
        f"- **Data Sources:** {', '.join(rn.data_sources) if rn.data_sources else 'None'}"
    )
    lines.append(f"- **Search Retries (Broadening) Used:** {rn.search_retries_used}")
    lines.append(f"- **Analysis Batches Processed:** {rn.batches_processed}")

    if rn.questions_asked:
        lines.append("- **Clarifying Questions & Answers:**")
        for idx, q in enumerate(rn.questions_asked):
            ans = rn.answers_given[idx] if idx < len(rn.answers_given) else "(no answer)"
            lines.append(f"  {idx + 1}. **Q:** {q}  \n     **A:** {ans}")
    else:
        lines.append("- **Clarifying Questions:** None (request was clear on intake).")

    if rn.assumptions:
        lines.append("- **Assumptions Made:**")
        for item in rn.assumptions:
            lines.append(f"  - {item}")

    if comp.notes:
        lines.append("- **Compensation Normalization Notes:**")
        for note in comp.notes:
            lines.append(f"  - {note}")

    if rn.warnings:
        lines.append("- **Warnings / API Notes:**")
        for warn in rn.warnings:
            lines.append(f"  - {warn}")

    lines.append("")
    return "\n".join(lines)


def save_sample_outputs(
    output_dir: str | Path,
    brief_json: dict,
    brief_markdown: str,
    questions_asked: list[str] | None = None,
    answers_given: list[str] | None = None,
) -> dict[str, Path]:
    """Save JSON brief, Markdown brief, and optional HITL interaction log into a sample folder."""
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)

    json_path = target / "brief.json"
    md_path = target / "brief.md"
    hitl_path = target / "clarification.json"

    json_path.write_text(json.dumps(brief_json, indent=2), encoding="utf-8")
    md_path.write_text(brief_markdown, encoding="utf-8")
    hitl_path.write_text(
        json.dumps(
            {
                "clarifying_pause_triggered": bool(questions_asked),
                "questions_asked": questions_asked or [],
                "answers_given": answers_given or [],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"json": json_path, "markdown": md_path, "clarification": hitl_path}
