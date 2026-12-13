"""LangGraph StateGraph definition for the Talent Market Scout Agent."""

from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.types import Send, interrupt

from talent_scout.analysis.merger import (
    CANONICAL_SKILLS,
    canonicalize_skill,
    merge_batch_extractions,
)
from talent_scout.analysis.salary import default_currency_for_country
from talent_scout.config import (
    Settings,
    build_fallback_llm,
    build_llm,
    get_settings,
    invoke_structured,
)
from talent_scout.formatters import render_brief_markdown
from talent_scout.memory import (
    create_preference_store,
    load_user_preferences,
    save_user_preferences,
)
from talent_scout.prompts import (
    BATCH_ANALYSIS_SYSTEM,
    BRIEF_GENERATION_SYSTEM,
    CLARIFICATION_MERGE_SYSTEM,
    INTAKE_ASSESSMENT_SYSTEM,
    SEARCH_PLAN_SYSTEM,
    TOOL_CALLING_SYSTEM,
)
from talent_scout.schemas import (
    BatchExtraction,
    BatchPostingAnnotation,
    BriefRecommendations,
    ClarificationAssessment,
    ClarificationMerge,
    ConfidenceLevel,
    HiringOutlook,
    JobPosting,
    MarketBrief,
    MarketInsight,
    MarketMetrics,
    RunNotes,
    SearchPlan,
)
from talent_scout.state import ScoutState
from talent_scout.tools.jobs_api import build_search_jobs_tool, deduplicate_postings

logger = logging.getLogger(__name__)


def _calibrate_confidence(category: str, metrics: MarketMetrics) -> tuple[ConfidenceLevel, int]:
    """Compute calibrated confidence level & backing count from verified metrics."""
    if category == "Compensation":
        count = metrics.compensation.disclosed_count
        if count >= 15:
            return "High", count
        if count >= 5:
            return "Medium", count
        return "Low", count

    count = metrics.relevant_postings_count
    if count >= 30:
        return "High", count
    if count >= 10:
        return "Medium", count
    return "Low", count


def _fallback_extract_skills_from_text(text: str) -> list[str]:
    """Deterministic keyword fallback when an LLM batch fails or omits an annotation."""
    lowered = f" {(text or '').lower()} "
    found: set[str] = set()
    for alias, canon in CANONICAL_SKILLS.items():
        pattern = r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])"
        if re.search(pattern, lowered):
            found.add(canon)
    return sorted(found)[:10]


def _format_batch_for_llm(batch_postings: list[dict[str, Any]]) -> str:
    compact_rows = []
    for raw in batch_postings:
        p = JobPosting.model_validate(raw)
        salary_summary = "Not disclosed"
        if p.salary_min is not None or p.salary_max is not None:
            salary_summary = (
                f"{p.salary_currency or ''} {p.salary_min}-{p.salary_max} "
                f"({p.salary_period}, predicted={p.salary_is_predicted})"
            ).strip()
        compact_rows.append(
            {
                "posting_id": p.posting_id,
                "title": p.title,
                "company": p.company,
                "location": p.location,
                "api_salary": salary_summary,
                "description": (p.description or "")[:650],
            }
        )
    return json.dumps(compact_rows, ensure_ascii=False)


def _deterministic_fallback_brief(
    role: str,
    location: str,
    metrics: MarketMetrics,
    run_notes: RunNotes,
) -> MarketBrief:
    """Safe deterministic fallback brief if LLM generation exhausts retries."""
    comp = metrics.compensation
    demand_conf, demand_n = _calibrate_confidence("Demand", metrics)
    pay_conf, pay_n = _calibrate_confidence("Compensation", metrics)
    skills_conf, skills_n = _calibrate_confidence("Skills", metrics)

    top_skill_names = [s.skill for s in metrics.top_skills[:5]]
    top_emp_names = [e.company for e in metrics.top_employers[:3]]

    if comp.disclosed_count > 0 and comp.p25_pay and comp.p75_pay:
        salary_band = (
            f"{comp.currency} {comp.p25_pay:,.0f} – {comp.p75_pay:,.0f} annual "
            f"(median {comp.currency} {comp.median_pay:,.0f})"
        )
    else:
        salary_band = f"Insufficient disclosed {comp.currency} salary data in sampled postings."

    if metrics.relevant_postings_count == 0:
        outlook = HiringOutlook(
            rating="Hard to fill",
            one_line_reason="No matching postings were retrieved; verify API keys or widen role/location scope.",
        )
    elif metrics.relevant_postings_count >= 40 and len(metrics.top_employers) >= 5:
        outlook = HiringOutlook(
            rating="Competitive",
            one_line_reason=f"{metrics.relevant_postings_count} active postings across multiple employers indicate brisk competition for candidates.",
        )
    else:
        outlook = HiringOutlook(
            rating="Favourable" if metrics.relevant_postings_count < 25 else "Competitive",
            one_line_reason=f"Observed {metrics.relevant_postings_count} relevant postings in this market snapshot.",
        )

    insights = [
        MarketInsight(
            category="Demand",
            finding=(
                f"Identified {metrics.relevant_postings_count} relevant postings "
                f"({metrics.recent_7d_count} posted within 7 days)"
                + (f", led by {', '.join(top_emp_names)}." if top_emp_names else ".")
            ),
            confidence=demand_conf,
            evidence_postings=demand_n,
            confidence_rationale=f"Based on {demand_n} relevant postings (High >=30, Medium 10-29, Low <10).",
        ),
        MarketInsight(
            category="Compensation",
            finding=(
                f"{comp.disclosure_share_pct:.1f}% of relevant postings ({comp.disclosed_count}/{comp.total_relevant_postings}) "
                f"disclosed pay; {salary_band}."
            ),
            confidence=pay_conf,
            evidence_postings=pay_n,
            confidence_rationale=f"Based on {pay_n} pay-disclosed postings (High >=15, Medium 5-14, Low <5).",
        ),
        MarketInsight(
            category="Skills",
            finding=(
                f"Most-requested skills: {', '.join(top_skill_names)}."
                if top_skill_names
                else "Skill signal was limited across sampled job descriptions."
            ),
            confidence=skills_conf,
            evidence_postings=skills_n,
            confidence_rationale=f"Extracted once per posting across {skills_n} relevant postings.",
        ),
    ]

    return MarketBrief(
        role=role,
        location=location,
        generated_at=datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        summary=(
            f"This talent market brief covers {role} hiring in {location} based on "
            f"{metrics.relevant_postings_count} verified relevant postings. "
            f"Pay transparency stands at {comp.disclosure_share_pct:.1f}%, and the overall market outlook is {outlook.rating}."
        ),
        insights=insights,
        recommendations=BriefRecommendations(
            suggested_job_title=role,
            salary_band=salary_band,
            top_skills_to_lead=top_skill_names or ["Core domain expertise"],
            sourcing_notes="Lead job ads with top verified skills and transparent pay ranges where market disclosure is low.",
        ),
        hiring_outlook=outlook,
        metrics=metrics,
        run_notes=run_notes,
    )


def create_initial_state(
    raw_query: str,
    *,
    user_id: str = "default",
    role: str | None = None,
    location: str | None = None,
    seniority: str | None = None,
    work_mode: str | None = None,
    currency: str | None = None,
    require_plan_approval: bool = False,
    min_postings_threshold: int | None = None,
) -> ScoutState:
    """Create a well-typed initial ScoutState for invoking the LangGraph workflow."""
    cfg = get_settings()
    return {
        "user_id": user_id or "default",
        "raw_query": raw_query.strip(),
        "role": role,
        "location": location,
        "country_code": "us",
        "seniority": seniority,
        "work_mode": work_mode,
        "currency": (currency or "").upper().strip(),
        "is_clear": False,
        "ambiguity_reasons": [],
        "clarifying_questions": [],
        "clarifying_answers": [],
        "require_plan_approval": require_plan_approval,
        "search_plan": None,
        "postings": [],
        "raw_postings_count": 0,
        "search_retry_count": 0,
        "min_postings_threshold": min_postings_threshold or cfg.min_postings_threshold,
        "api_errors": [],
        "data_sources_used": [],
        "batch_extractions": [],
        "market_metrics": None,
        "assumptions": [],
        "run_notes_log": [],
        "brief_json": None,
        "brief_markdown": None,
    }


def build_scout_graph(
    settings: Settings | None = None,
    llm: BaseChatModel | None = None,
    fallback_llm: BaseChatModel | None = None,
    jobs_tool: Any | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    store: BaseStore | None = None,
):
    """Build and compile the Talent Market Scout LangGraph StateGraph."""
    cfg = settings or get_settings()
    primary_llm = llm or build_llm(cfg)
    backup_llm = fallback_llm if fallback_llm is not None else build_fallback_llm(cfg)
    bound_jobs_tool = jobs_tool or build_search_jobs_tool(cfg)
    cp = checkpointer or MemorySaver()
    mem_store = store or create_preference_store(cfg.store_file_path)

    # ------------------------------------------------------------------
    # Node 1: Intake request + read long-term memory + assess clarity
    # ------------------------------------------------------------------
    def intake_request(state: ScoutState, *, store: BaseStore) -> dict[str, Any]:
        user_id = state.get("user_id") or "default"
        prefs = load_user_preferences(store, user_id)

        assumptions: list[str] = []
        run_logs: list[str] = []

        preferred_currency = state.get("currency") or prefs.get("currency") or ""
        preferred_work_mode = state.get("work_mode") or prefs.get("work_mode")
        if not state.get("currency") and prefs.get("currency"):
            run_logs.append(f"Loaded saved currency preference '{prefs['currency']}' from LangGraph Store.")
        if not state.get("work_mode") and prefs.get("work_mode"):
            run_logs.append(f"Loaded saved work mode preference '{prefs['work_mode']}' from LangGraph Store.")

        user_payload = {
            "raw_query": state["raw_query"],
            "explicit_role": state.get("role"),
            "explicit_location": state.get("location"),
            "seniority": state.get("seniority"),
            "work_mode": preferred_work_mode,
            "currency": preferred_currency or None,
        }
        messages = [
            SystemMessage(content=INTAKE_ASSESSMENT_SYSTEM),
            HumanMessage(content=json.dumps(user_payload)),
        ]
        assessment = invoke_structured(
            primary_llm,
            ClarificationAssessment,
            messages,
            fallback_llm=backup_llm,
        )

        questions = list(assessment.questions)
        if not assessment.is_clear and not questions:
            questions = [
                "Could you clarify the specific job specialization/discipline and target city or region?"
            ]

        country_code = assessment.country_code or "us"
        resolved_currency = (
            state.get("currency")
            or assessment.currency
            or prefs.get("currency")
            or default_currency_for_country(country_code)
        ).upper()

        if not state.get("currency") and not assessment.currency and not prefs.get("currency"):
            assumptions.append(f"Inferred default reporting currency {resolved_currency} from country '{country_code}'.")

        return {
            "role": state.get("role") or assessment.role,
            "location": state.get("location") or assessment.location,
            "country_code": country_code,
            "seniority": state.get("seniority") or assessment.seniority,
            "work_mode": preferred_work_mode or assessment.work_mode,
            "currency": resolved_currency,
            "is_clear": assessment.is_clear,
            "ambiguity_reasons": assessment.ambiguity_reasons,
            "clarifying_questions": questions if not assessment.is_clear else [],
            "assumptions": assumptions,
            "run_notes_log": run_logs,
        }

    def route_after_intake(state: ScoutState) -> str:
        return "plan_search" if state.get("is_clear") else "clarify_with_user"

    # ------------------------------------------------------------------
    # Node 2: Human-in-the-loop pause #1 (Clarify ambiguous requests)
    # ------------------------------------------------------------------
    def clarify_with_user(state: ScoutState, *, store: BaseStore) -> dict[str, Any]:
        questions = state.get("clarifying_questions") or [
            "Please specify the exact job discipline and target city/region."
        ]
        resume_payload = interrupt(
            {
                "type": "clarification",
                "questions": questions,
                "ambiguity_reasons": state.get("ambiguity_reasons", []),
                "current_request": {
                    "raw_query": state["raw_query"],
                    "role": state.get("role"),
                    "location": state.get("location"),
                    "seniority": state.get("seniority"),
                    "work_mode": state.get("work_mode"),
                    "currency": state.get("currency"),
                },
            }
        )

        if isinstance(resume_payload, dict):
            raw_answers = resume_payload.get("answers")
            if isinstance(raw_answers, list):
                answers_list = [str(a).strip() for a in raw_answers]
            elif raw_answers is not None:
                answers_list = [str(raw_answers).strip()]
            else:
                answers_list = [json.dumps(resume_payload)]
        else:
            answers_list = [str(resume_payload).strip()]

        merge_prompt = {
            "original_request": state["raw_query"],
            "initial_role": state.get("role"),
            "initial_location": state.get("location"),
            "questions_asked": questions,
            "user_answers": answers_list,
            "current_currency": state.get("currency"),
        }
        merged = invoke_structured(
            primary_llm,
            ClarificationMerge,
            [
                SystemMessage(content=CLARIFICATION_MERGE_SYSTEM),
                HumanMessage(content=json.dumps(merge_prompt)),
            ],
            fallback_llm=backup_llm,
        )

        assumptions = list(merged.assumptions_made)
        if merged.answer_was_vague and not assumptions:
            assumptions.append(
                f"Clarifying answer was broad; proceeded with '{merged.role}' in '{merged.location}'."
            )

        resolved_currency = (
            merged.currency or default_currency_for_country(merged.country_code)
        ).upper()

        user_id = state.get("user_id") or "default"
        if merged.currency or merged.work_mode:
            save_user_preferences(
                store,
                user_id,
                {"currency": merged.currency, "work_mode": merged.work_mode},
                store_file_path=cfg.store_file_path,
            )

        return {
            "role": merged.role,
            "location": merged.location,
            "country_code": merged.country_code,
            "seniority": merged.seniority or state.get("seniority"),
            "work_mode": merged.work_mode or state.get("work_mode"),
            "currency": resolved_currency,
            "is_clear": True,
            "clarifying_answers": answers_list,
            "assumptions": assumptions,
            "run_notes_log": ["Resumed from clarifying pause with user answers."],
        }

    # ------------------------------------------------------------------
    # Node 3: Draft Search Plan + Optional Pause #2 (Approve / Edit Plan)
    # ------------------------------------------------------------------
    def plan_search(state: ScoutState) -> dict[str, Any]:
        plan_input = {
            "role": state.get("role") or state["raw_query"],
            "location": state.get("location") or "United States",
            "country_code": state.get("country_code") or "us",
            "seniority": state.get("seniority"),
            "work_mode": state.get("work_mode"),
            "target_postings": cfg.default_target_postings,
        }
        plan = invoke_structured(
            primary_llm,
            SearchPlan,
            [
                SystemMessage(content=SEARCH_PLAN_SYSTEM),
                HumanMessage(content=json.dumps(plan_input)),
            ],
            fallback_llm=backup_llm,
        )
        return {
            "search_plan": plan.model_dump(),
            "run_notes_log": [
                f"Drafted search plan: variants={plan.title_variants}, location='{plan.location}', "
                f"window={plan.date_range_days}d, target={plan.target_postings}."
            ],
        }

    def route_after_plan(state: ScoutState) -> str:
        return "approve_search_plan" if state.get("require_plan_approval") else "fetch_postings"

    def approve_search_plan(state: ScoutState) -> dict[str, Any]:
        current_plan = state.get("search_plan") or {}
        decision = interrupt(
            {
                "type": "plan_approval",
                "search_plan": current_plan,
                "message": "Review, approve, or edit the search plan before querying the jobs API.",
            }
        )

        if isinstance(decision, dict) and isinstance(decision.get("search_plan"), dict):
            merged_plan = {**current_plan, **decision["search_plan"]}
            validated = SearchPlan.model_validate(merged_plan)
            return {
                "search_plan": validated.model_dump(),
                "run_notes_log": ["User edited and approved the search plan before fetching."],
            }

        if isinstance(decision, dict) and any(
            k in decision for k in ("title_variants", "location", "date_range_days", "target_postings")
        ):
            editable = {
                k: v
                for k, v in decision.items()
                if k in SearchPlan.model_fields and v is not None
            }
            validated = SearchPlan.model_validate({**current_plan, **editable})
            return {
                "search_plan": validated.model_dump(),
                "run_notes_log": ["User updated search plan parameters before fetching."],
            }

        return {"run_notes_log": ["User approved the search plan as drafted."]}

    # ------------------------------------------------------------------
    # Node 4: Fetch postings via LLM tool calling + deduplication
    # ------------------------------------------------------------------
    def fetch_postings(state: ScoutState) -> dict[str, Any]:
        plan = SearchPlan.model_validate(state["search_plan"])
        existing = [JobPosting.model_validate(p) for p in (state.get("postings") or [])]

        tool_llm = primary_llm.bind_tools([bound_jobs_tool])
        prompt_payload = {
            "search_plan": plan.model_dump(),
            "already_collected_count": len(existing),
            "retry_attempt": state.get("search_retry_count", 0),
        }
        messages: list[Any] = [
            SystemMessage(content=TOOL_CALLING_SYSTEM),
            HumanMessage(content=json.dumps(prompt_payload)),
        ]

        newly_fetched: list[JobPosting] = []
        sources_seen: list[str] = []
        errors_seen: list[str] = []
        raw_added = 0

        def _consume_tool_output(raw_output: str) -> None:
            nonlocal raw_added
            try:
                parsed = json.loads(raw_output) if isinstance(raw_output, str) else raw_output
            except Exception as exc:
                errors_seen.append(f"Malformed tool JSON output: {exc}")
                return

            if not isinstance(parsed, dict):
                return
            src = parsed.get("source")
            if src:
                sources_seen.append(str(src))
            if parsed.get("warning"):
                errors_seen.append(str(parsed["warning"]))
            if not parsed.get("ok") and parsed.get("error"):
                errors_seen.append(str(parsed["error"]))

            for item in parsed.get("postings") or []:
                try:
                    newly_fetched.append(JobPosting.model_validate(item))
                    raw_added += 1
                except Exception as exc:
                    logger.warning("Skipping invalid job record from tool: %s", exc)

        # Allow up to 2 tool-calling rounds so the LLM can fetch multiple pages/variants if needed.
        max_tool_rounds = 2
        total_tool_calls = 0
        executed_queries: list[dict[str, Any]] = []
        for round_idx in range(max_tool_rounds):
            try:
                ai_msg = tool_llm.invoke(messages)
            except Exception as exc:
                if "thought_signature" in str(exc) and round_idx > 0:
                    # Gemini 3.x requires thought_signature on replayed functionCall history;
                    # start a clean follow-up prompt summarizing Round 1 instead of failing.
                    followup_payload = {
                        "search_plan": plan.model_dump(),
                        "already_collected_count": len(existing) + len(newly_fetched),
                        "queries_already_executed": executed_queries,
                        "instruction": (
                            "Call search_jobs for another title variant or page=2 if more postings are needed, "
                            "otherwise reply with a short text summary."
                        ),
                    }
                    fresh_msgs = [
                        SystemMessage(content=TOOL_CALLING_SYSTEM),
                        HumanMessage(content=json.dumps(followup_payload)),
                    ]
                    try:
                        ai_msg = tool_llm.invoke(fresh_msgs)
                    except Exception as retry_exc:
                        errors_seen.append(f"Tool-calling follow-up failed: {retry_exc}")
                        break
                elif backup_llm is not None:
                    try:
                        ai_msg = backup_llm.bind_tools([bound_jobs_tool]).invoke(messages)
                    except Exception as backup_exc:
                        errors_seen.append(
                            f"Tool-calling LLM invocation failed: {exc}; fallback failed: {backup_exc}"
                        )
                        break
                else:
                    errors_seen.append(f"Tool-calling LLM invocation failed: {exc}")
                    break

            messages.append(ai_msg)
            tool_calls = getattr(ai_msg, "tool_calls", None) or []

            if not tool_calls:
                if round_idx == 0 and total_tool_calls == 0:
                    # Graceful safety net if a model ignores bound tools on the first round.
                    fallback_args = {
                        "query": plan.title_variants[0],
                        "location": plan.location,
                        "country_code": plan.country_code,
                        "page": 1,
                        "results_per_page": min(plan.target_postings, 50),
                        "max_days_old": plan.date_range_days,
                    }
                    raw_out = bound_jobs_tool.invoke(fallback_args)
                    _consume_tool_output(raw_out)
                    errors_seen.append(
                        "Model emitted no tool call; executed search_jobs fallback for primary variant."
                    )
                break

            for tc in tool_calls[:4]:
                total_tool_calls += 1
                tc_args = tc.get("args") or {}
                executed_queries.append(
                    {
                        "query": tc_args.get("query"),
                        "location": tc_args.get("location"),
                        "page": tc_args.get("page", 1),
                    }
                )
                try:
                    tool_result = bound_jobs_tool.invoke(tc_args)
                except Exception as exc:
                    tool_result = json.dumps({"ok": False, "error": str(exc), "postings": []})
                _consume_tool_output(tool_result)
                messages.append(
                    ToolMessage(
                        content=str(tool_result)[:12000],
                        tool_call_id=str(tc.get("id") or f"call_{total_tool_calls}"),
                    )
                )

            if len(existing) + len(newly_fetched) >= plan.target_postings:
                break

        combined = deduplicate_postings(existing + newly_fetched)
        new_raw_total = state.get("raw_postings_count", 0) + raw_added

        return {
            "postings": [p.model_dump() for p in combined],
            "raw_postings_count": new_raw_total,
            "data_sources_used": sorted(set(sources_seen)),
            "api_errors": errors_seen,
            "run_notes_log": [
                f"Fetch pass #{state.get('search_retry_count', 0) + 1}: "
                f"added {raw_added} raw postings -> {len(combined)} deduplicated total."
            ],
        }

    def route_after_fetch(state: ScoutState) -> str:
        postings = state.get("postings") or []
        threshold = state.get("min_postings_threshold", cfg.min_postings_threshold)
        retries = state.get("search_retry_count", 0)
        errors = " ".join(state.get("api_errors") or []).lower()

        # Do not burn retries if credentials are completely missing/invalid and 0 postings came back.
        auth_blocked = len(postings) == 0 and (
            "authentication failed" in errors or "are missing in .env" in errors
        )
        if not auth_blocked and len(postings) < threshold and retries < 2:
            return "broaden_search"
        return "dispatch_analysis"

    # ------------------------------------------------------------------
    # Node 5: Broaden search on low-volume results (at most 2 retries)
    # ------------------------------------------------------------------
    def broaden_search(state: ScoutState) -> dict[str, Any]:
        next_retry = state.get("search_retry_count", 0) + 1
        current_plan = SearchPlan.model_validate(state["search_plan"])

        broaden_prompt = {
            "retry_number": next_retry,
            "current_plan": current_plan.model_dump(),
            "postings_found_so_far": len(state.get("postings") or []),
            "instruction": (
                "Retry 1: broaden title_variants (drop seniority prefixes, add adjacent job titles) and expand date_range_days to at least 60."
                if next_retry == 1
                else "Retry 2 (final): widen location to state/metro/country level, include broader title variants, and expand date_range_days to 90."
            ),
        }

        try:
            broadened = invoke_structured(
                primary_llm,
                SearchPlan,
                [
                    SystemMessage(content=SEARCH_PLAN_SYSTEM),
                    HumanMessage(content=json.dumps(broaden_prompt)),
                ],
                fallback_llm=backup_llm,
            )
        except Exception:
            # Deterministic safe broadening fallback
            role_base = re.sub(
                r"\b(senior|sr|junior|jr|lead|principal|staff|intern)\b",
                "",
                current_plan.title_variants[0],
                flags=re.IGNORECASE,
            ).strip() or current_plan.title_variants[0]
            broadened = SearchPlan(
                title_variants=list(dict.fromkeys([role_base, *current_plan.title_variants]))[:3],
                location=current_plan.location if next_retry == 1 else current_plan.country_code.upper(),
                country_code=current_plan.country_code,
                date_range_days=60 if next_retry == 1 else 90,
                target_postings=current_plan.target_postings,
                work_mode=current_plan.work_mode,
                seniority=None,
                rationale=f"Deterministic broadening pass #{next_retry} after low result count.",
            )

        note = (
            f"Broadened search (retry {next_retry}/2) after finding {len(state.get('postings') or [])} "
            f"postings: titles={broadened.title_variants}, location='{broadened.location}', "
            f"window={broadened.date_range_days}d."
        )
        return {
            "search_retry_count": next_retry,
            "search_plan": broadened.model_dump(),
            "assumptions": [note],
            "run_notes_log": [note],
        }

    # ------------------------------------------------------------------
    # Node 6 & 7: Fan out parallel batches via LangGraph Send API
    # ------------------------------------------------------------------
    def dispatch_analysis(state: ScoutState) -> dict[str, Any]:
        """Anchor node before parallel Send fan-out."""
        return {}

    def fan_out_batches(state: ScoutState) -> list[Send] | str:
        postings = state.get("postings") or []
        if not postings:
            return "merge_analysis"

        batch_size = max(1, cfg.batch_size)
        chunks = [postings[i : i + batch_size] for i in range(0, len(postings), batch_size)]
        return [
            Send(
                "analyze_batch",
                {
                    "batch_index": idx,
                    "batch_postings": chunk,
                    "role": state.get("role") or state["raw_query"],
                    "location": state.get("location") or "",
                },
            )
            for idx, chunk in enumerate(chunks)
        ]

    def analyze_batch(payload: dict[str, Any]) -> dict[str, Any]:
        batch_index = int(payload.get("batch_index", 0))
        batch_postings = payload.get("batch_postings") or []
        target_role = payload.get("role") or ""
        target_location = payload.get("location") or ""

        user_prompt = (
            f"Target role: {target_role}\n"
            f"Target location: {target_location}\n"
            f"Batch index: {batch_index}\n"
            f"Postings JSON:\n{_format_batch_for_llm(batch_postings)}"
        )

        extraction: BatchExtraction | None = None
        try:
            extraction = invoke_structured(
                primary_llm,
                BatchExtraction,
                [
                    SystemMessage(content=BATCH_ANALYSIS_SYSTEM),
                    HumanMessage(content=user_prompt),
                ],
                fallback_llm=backup_llm,
            )
        except Exception as exc:
            logger.warning("Batch %d LLM analysis failed; using deterministic skill fallback: %s", batch_index, exc)

        expected_ids = [str(p.get("posting_id")) for p in batch_postings]
        by_id: dict[str, BatchPostingAnnotation] = {}
        observations: list[str] = []

        if extraction is not None:
            observations = list(extraction.batch_observations)
            for ann in extraction.annotations:
                # Canonicalize and dedupe per posting here too as defense-in-depth
                dedup_skills = list(
                    dict.fromkeys(
                        s for s in (canonicalize_skill(sk) for sk in ann.skills) if s
                    )
                )
                ann.skills = dedup_skills
                by_id[ann.posting_id] = ann

        # Fill any missing posting annotations safely so no posting is silently dropped.
        complete_annotations: list[BatchPostingAnnotation] = []
        raw_by_id = {str(p.get("posting_id")): p for p in batch_postings}
        for pid in expected_ids:
            if pid in by_id:
                complete_annotations.append(by_id[pid])
            else:
                raw_p = raw_by_id[pid]
                text_blob = f"{raw_p.get('title', '')} {raw_p.get('description', '')}"
                complete_annotations.append(
                    BatchPostingAnnotation(
                        posting_id=pid,
                        is_relevant=True,
                        relevance_reason="Fallback annotation",
                        skills=_fallback_extract_skills_from_text(text_blob),
                    )
                )

        final_batch = BatchExtraction(
            batch_index=batch_index,
            annotations=complete_annotations,
            batch_observations=observations,
        )
        return {"batch_extractions": [final_batch.model_dump()]}

    # ------------------------------------------------------------------
    # Node 8: Merge batch extractions deterministically
    # ------------------------------------------------------------------
    def merge_analysis(state: ScoutState) -> dict[str, Any]:
        deduped = [JobPosting.model_validate(p) for p in (state.get("postings") or [])]
        metrics = merge_batch_extractions(
            raw_postings_count=state.get("raw_postings_count", len(deduped)),
            deduped_postings=deduped,
            batch_extractions=state.get("batch_extractions") or [],
            target_currency=state.get("currency") or "USD",
        )

        extra_assumptions: list[str] = []
        threshold = state.get("min_postings_threshold", cfg.min_postings_threshold)
        if metrics.relevant_postings_count < threshold:
            extra_assumptions.append(
                f"Only {metrics.relevant_postings_count} relevant postings were available "
                f"(below target minimum {threshold}) after {state.get('search_retry_count', 0)} broadening retries."
            )

        return {
            "market_metrics": metrics.model_dump(),
            "assumptions": extra_assumptions,
            "run_notes_log": [
                f"Merged {metrics.batches_processed} batch(es): "
                f"{metrics.relevant_postings_count} relevant postings, "
                f"{metrics.compensation.disclosed_count} with usable salary."
            ],
        }

    # ------------------------------------------------------------------
    # Node 9: Generate structured MarketBrief (JSON + Markdown) + update Store
    # ------------------------------------------------------------------
    def generate_brief(state: ScoutState, *, store: BaseStore) -> dict[str, Any]:
        metrics = MarketMetrics.model_validate(state["market_metrics"])
        role = state.get("role") or state["raw_query"]
        location = state.get("location") or "Unspecified"
        now_str = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")

        warnings = list(dict.fromkeys(state.get("api_errors") or []))
        sources = list(dict.fromkeys(state.get("data_sources_used") or []))
        assumptions = list(dict.fromkeys(state.get("assumptions") or []))

        verified_run_notes = RunNotes(
            questions_asked=list(state.get("clarifying_questions") or []),
            answers_given=list(state.get("clarifying_answers") or []),
            raw_postings_fetched=metrics.raw_postings_count,
            deduped_postings=metrics.deduped_postings_count,
            relevant_postings_analysed=metrics.relevant_postings_count,
            search_retries_used=state.get("search_retry_count", 0),
            batches_processed=metrics.batches_processed,
            data_sources=sources,
            assumptions=assumptions,
            warnings=warnings,
        )

        brief_input = {
            "role": role,
            "location": location,
            "generated_at": now_str,
            "seniority": state.get("seniority"),
            "work_mode": state.get("work_mode"),
            "currency": state.get("currency"),
            "search_plan": state.get("search_plan"),
            "metrics": metrics.model_dump(),
            "run_notes": verified_run_notes.model_dump(),
        }

        try:
            brief = invoke_structured(
                primary_llm,
                MarketBrief,
                [
                    SystemMessage(content=BRIEF_GENERATION_SYSTEM),
                    HumanMessage(content=json.dumps(brief_input)),
                ],
                fallback_llm=backup_llm,
            )
            # Enforce exact deterministic grounding on metrics, run_notes, and confidence thresholds.
            calibrated_insights: list[MarketInsight] = []
            for ins in brief.insights:
                conf, n_postings = _calibrate_confidence(ins.category, metrics)
                rationale = ins.confidence_rationale
                mismatched_tier_text = any(
                    other.lower() in rationale.lower()
                    for other in ("High", "Medium", "Low")
                    if other != conf
                )
                if ins.confidence != conf or mismatched_tier_text:
                    threshold_desc = (
                        "High >=15, Medium 5-14, Low <5 pay-disclosed postings"
                        if ins.category == "Compensation"
                        else "High >=30, Medium 10-29, Low <10 relevant postings"
                    )
                    rationale = f"Calibrated as {conf} based on {n_postings} postings ({threshold_desc})."
                calibrated_insights.append(
                    MarketInsight(
                        category=ins.category,
                        finding=ins.finding,
                        confidence=conf,
                        evidence_postings=n_postings,
                        confidence_rationale=rationale,
                    )
                )
            brief = MarketBrief(
                role=role,
                location=location,
                generated_at=now_str,
                summary=brief.summary,
                insights=calibrated_insights,
                recommendations=brief.recommendations,
                hiring_outlook=brief.hiring_outlook,
                metrics=metrics,
                run_notes=verified_run_notes,
            )
        except Exception as exc:
            logger.warning("Brief LLM generation failed; using deterministic fallback brief: %s", exc)
            verified_run_notes.warnings.append(
                f"LLM brief synthesis fallback used due to error: {exc}"
            )
            brief = _deterministic_fallback_brief(role, location, metrics, verified_run_notes)

        # Persist user currency/work-mode preferences across runs via LangGraph Store.
        user_id = state.get("user_id") or "default"
        save_user_preferences(
            store,
            user_id,
            {
                "currency": state.get("currency"),
                "work_mode": state.get("work_mode"),
            },
            store_file_path=cfg.store_file_path,
        )

        brief_json = brief.model_dump()
        brief_md = render_brief_markdown(brief)
        return {
            "brief_json": brief_json,
            "brief_markdown": brief_md,
        }

    # ------------------------------------------------------------------
    # Assemble explicit LangGraph StateGraph
    # ------------------------------------------------------------------
    builder = StateGraph(ScoutState)
    builder.add_node("intake_request", intake_request)
    builder.add_node("clarify_with_user", clarify_with_user)
    builder.add_node("plan_search", plan_search)
    builder.add_node("approve_search_plan", approve_search_plan)
    builder.add_node("fetch_postings", fetch_postings)
    builder.add_node("broaden_search", broaden_search)
    builder.add_node("dispatch_analysis", dispatch_analysis)
    builder.add_node("analyze_batch", analyze_batch)
    builder.add_node("merge_analysis", merge_analysis)
    builder.add_node("generate_brief", generate_brief)

    builder.add_edge(START, "intake_request")
    builder.add_conditional_edges(
        "intake_request",
        route_after_intake,
        {"clarify_with_user": "clarify_with_user", "plan_search": "plan_search"},
    )
    builder.add_edge("clarify_with_user", "plan_search")
    builder.add_conditional_edges(
        "plan_search",
        route_after_plan,
        {"approve_search_plan": "approve_search_plan", "fetch_postings": "fetch_postings"},
    )
    builder.add_edge("approve_search_plan", "fetch_postings")
    builder.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
        {"broaden_search": "broaden_search", "dispatch_analysis": "dispatch_analysis"},
    )
    builder.add_edge("broaden_search", "fetch_postings")
    builder.add_conditional_edges(
        "dispatch_analysis",
        fan_out_batches,
        ["analyze_batch", "merge_analysis"],
    )
    builder.add_edge("analyze_batch", "merge_analysis")
    builder.add_edge("merge_analysis", "generate_brief")
    builder.add_edge("generate_brief", END)

    return builder.compile(checkpointer=cp, store=mem_store)
