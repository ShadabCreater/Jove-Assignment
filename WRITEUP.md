# Talent Market Scout Agent — Technical Write-Up

## 1. Architecture: Graph, State & Separation of Concerns

The agent is modeled as an explicit **LangGraph `StateGraph`** backed by a typed `ScoutState` schema (`src/talent_scout/state.py`). A graph architecture fits this workflow cleanly because hiring market research has two non-linear control points—conditional human clarification and bounded search-broadening retries—plus a map-reduce step when job volume exceeds context limits.

Key design choices:
- **LLM for semantics, Python for math**: The LLM decides ambiguity (`ClarificationAssessment`), crafts `SearchPlan` variants, emits `@tool search_jobs` calls via `bind_tools`, extracts per-posting relevance and canonical skills (`BatchExtraction`), and writes executive narrative (`MarketBrief`). All quantitative work—deduplication, period/FX salary normalization, P25/median/P75 quantiles, once-per-posting skill counting, and confidence threshold enforcement—runs deterministically in Python (`analysis/salary.py`, `analysis/merger.py`). After generation, `generate_brief` re-pins `metrics`, `run_notes`, and insight `confidence` levels to verified state values so the LLM cannot hallucinate or drift numbers.
- **Parallel Batching via `Send` API**: `dispatch_analysis` chunks deduplicated postings into batches of 50 (`BATCH_SIZE=50`), ensuring >200 postings never overflow the model's context window. Each chunk runs in parallel via `Send("analyze_batch", ...)` and merges via the `batch_extractions: Annotated[list[dict], operator.add]` reducer.
- **Reliability & Long-Term Memory**: `invoke_structured` wraps `.with_structured_output()` with automatic retry and optional fallback provider (`LLM_FALLBACK_PROVIDER`). A LangGraph `InMemoryStore` (hydrated from `.talent_scout_memory.json`) stores user preferences such as preferred currency and work mode across runs (`user_preferences/<user_id>`).

## 2. Human-in-the-Loop (HITL) Design

The graph implements two `interrupt()` / `Command(resume=...)` gates over a shared checkpointer (`MemorySaver`):
1. **Mandatory Step 2 Clarification (`clarify_with_user`)**: After `intake_request`, a conditional edge checks `state["is_clear"]`. Ambiguous inputs like `"Engineer, Texas"` pause with 1–3 targeted questions (`interrupt(...)`), saving full graph state on the active `thread_id`. When the user replies via CLI or FastAPI (`/api/runs/{thread_id}/resume`), `Command(resume=...)` resumes execution inside `clarify_with_user` and merges answers via `ClarificationMerge`. Clear inputs like `"Data Analyst, Bangalore"` bypass this node completely. If a user gives a vague answer (e.g., `"anything works"`), `ClarificationMerge` sets `answer_was_vague=True`, records an explicit assumption, and proceeds without looping.
2. **Optional Search Plan Approval (`approve_search_plan`)**: When `require_plan_approval=True`, a second `interrupt()` lets the user inspect and modify `title_variants`, `location`, `date_range_days`, or `target_postings` before `fetch_postings` runs.

## 3. Failure Modes (Honest Assessment)

1. **Truncated Descriptions in Public Jobs APIs**: Adzuna search endpoints return truncated snippets rather than full HTML job descriptions. Skill frequencies reflect skills mentioned early in the ad and can undercount secondary tools.
2. **Predicted vs. Disclosed Salaries**: Adzuna marks some salaries with `salary_is_predicted="1"`. While flagged in `compensation.notes`, mixing predicted and employer-stated pay can smooth real market variance.
3. **Geography & Synonym Mismatches**: Queries like `"Bangalore"` vs `"Bengaluru"` or `"Texas"` statewide searches depend on how the jobs API indexes location strings; strict city filters can under-fetch until `broaden_search` widens the query.
4. **Static FX & Period Heuristics**: When a posting omits explicit pay period (`annual`/`monthly`/`hourly`), threshold heuristics (e.g., USD `<= 250` -> hourly) could misclassify unusual day/project rates, and cross-currency conversion uses static reference FX multipliers.
5. **Ephemeral Checkpointer**: `MemorySaver` stores active paused threads in RAM; restarting the web server loses unresumed threads.

## 4. What's Next (With More Time)

- **Persistent Production Checkpointer & Store**: Swap `MemorySaver` / JSON-backed `InMemoryStore` for `PostgresSaver` and `PostgresStore` so paused HITL threads survive server restarts and horizontal scaling.
- **Full-JD Enrichment & Employer Deduplication**: Fetch full job descriptions where permitted and cluster staffing agency reposts of the same underlying client requisition.
- **Automated Quality Evaluation**: Build a golden benchmark dataset of 20 hiring requests to measure clarification precision, skill F1, and brief groundedness across model upgrades.
