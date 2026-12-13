# Talent Market Scout Agent

**Live Deployed App:** https://talent-market-scout-mu.vercel.app

A human-in-the-loop AI agent built with **LangGraph** and **LangChain** that turns a hiring request into an evidence-backed talent market brief for Customer Success Managers: open job volume, normalized compensation bands, top skills, hiring outlook, and confidence-calibrated insights.

## What It Does

1. **Intake & Ambiguity Detection (`intake_request`)**: Parses the hiring request, loads saved user preferences (e.g., currency, work mode) from a **LangGraph `Store`**, and decides whether the request is clear or needs clarification.
2. **Human-in-the-Loop Clarification (`clarify_with_user`)**: If ambiguous (e.g., `"Engineer, Texas"`), pauses using LangGraph `interrupt()`, asks 1–3 targeted questions, and resumes on the same thread via `Command(resume=...)` backed by `MemorySaver`. Clear requests (e.g., `"Data Analyst, Bangalore"`) skip this pause.
3. **Search Planning & Optional 2nd HITL Gate (`plan_search` -> `approve_search_plan`)**: Drafts a structured `SearchPlan` (title variants, location, country code, recency window, target volume). Optionally pauses for user approval/editing before querying the jobs API.
4. **Tool-Calling Fetch & Broadening Retry Loop (`fetch_postings` <-> `broaden_search`)**: Binds the `@tool search_jobs` tool (Adzuna primary API + optional keyless public fallback) to the LLM, deduplicates postings, and broadens/retries **at most twice** when postings fall below threshold.
5. **Parallel Batch Analysis (`Send` API -> `analyze_batch`)**: Splits postings into batches of up to 50 (so >200 postings stay safely inside LLM context windows) and fans out parallel analysis via LangGraph's `Send` API.
6. **Deterministic Aggregation & Structured Brief (`merge_analysis` -> `generate_brief`)**: Normalizes hourly/daily/monthly/annual pay into a single currency, computes median and middle 50% (P25–P75), counts canonicalized skills once per posting, enforces calibrated `High`/`Medium`/`Low` confidence thresholds, and produces Pydantic-validated **JSON + Markdown** briefs.

## Graph Architecture

```mermaid
graph TD
    __start__([__start__]) --> intake_request
    intake_request -. "ambiguous" .-> clarify_with_user
    intake_request -. "clear" .-> plan_search
    clarify_with_user --> plan_search
    plan_search -. "require_plan_approval=True" .-> approve_search_plan
    plan_search -. "auto" .-> fetch_postings
    approve_search_plan --> fetch_postings
    fetch_postings -. "too few & retries < 2" .-> broaden_search
    broaden_search --> fetch_postings
    fetch_postings -. "enough or retries == 2" .-> dispatch_analysis
    dispatch_analysis -. "LangGraph Send() chunks" .-> analyze_batch
    dispatch_analysis -. "0 postings" .-> merge_analysis
    analyze_batch --> merge_analysis
    merge_analysis --> generate_brief
    generate_brief --> __end__([__end__])
```

## Typed State Schema (`ScoutState`)

| Field | Purpose |
|---|---|
| `user_id`, `raw_query`, `role`, `location`, `country_code`, `seniority`, `work_mode`, `currency` | Core hiring request metadata & resolved currency |
| `is_clear`, `ambiguity_reasons`, `clarifying_questions`, `clarifying_answers` | Step 2 HITL assessment and Q&A history |
| `require_plan_approval`, `search_plan` | Controls optional 2nd HITL pause and stores active `SearchPlan` |
| `postings`, `raw_postings_count`, `search_retry_count`, `min_postings_threshold` | Deduplicated `JobPosting` list and broadening retry counter (max 2) |
| `api_errors`, `data_sources_used` | Append-only reducers tracking tool warnings, errors, and providers |
| `batch_extractions` | `Annotated[list[dict], operator.add]` collecting parallel `Send` branch outputs |
| `market_metrics` | Deterministic `MarketMetrics` (demand, P25/P50/P75 pay, canonical skill counts) |
| `assumptions`, `run_notes_log`, `brief_json`, `brief_markdown` | Audit trail and final structured deliverables |

## Confidence Tag Thresholds

- **High**: `>= 30` relevant postings (`>= 15` pay-disclosed postings for Compensation insights) with consistent evidence.
- **Medium**: `10–29` relevant postings (`5–14` pay-disclosed postings for Compensation insights), or mixed evidence.
- **Low**: `< 10` relevant postings (`< 5` pay-disclosed postings for Compensation insights), heavy search broadening, or fallback-only data.

## Setup

### 1. Install dependencies (Python 3.11+)

Using `uv` (recommended):

```bash
uv sync --extra dev
```

Or with standard `pip`:

```bash
python -m venv .venv
.venv\Scripts\activate  # On macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Configure API keys in `.env`

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Fill in at least one LLM key and your Adzuna credentials (both have free tiers):
- **LLM API (free tier available)**: Get `GEMINI_API_KEY` at [Google AI Studio](https://aistudio.google.com/apikey), or provide `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` (plus optional `LLM_FALLBACK_PROVIDER`).
- **Jobs API (free tier recommended)**: Register at [Adzuna Developer Portal](https://developer.adzuna.com/) for `ADZUNA_APP_ID` and `ADZUNA_APP_KEY`. If omitted and `ALLOW_PUBLIC_FALLBACK_JOBS=true`, the tool falls back to keyless public boards (The Muse / Remotive) with narrower local and pay coverage.

Never commit `.env` to git.

## How to Run

### CLI (Interactive HITL)

```bash
# Check environment & configured keys
uv run talent-scout --health

# Clear request
uv run talent-scout "Data Analyst, Bangalore"

# Ambiguous request (triggers Step 2 clarifying pause)
uv run talent-scout "Engineer, Texas"

# Enable 2nd HITL pause (approve/edit search plan) and persist user currency preference
uv run talent-scout "Backend Engineer, London" --user-id csm-riya --approve-plan
```

### Minimal Web UI (FastAPI)

```bash
uv run uvicorn app:app --reload
```

Open `http://127.0.0.1:8000` to run requests, answer clarifying prompts, edit search plans, inspect LangGraph Store user preferences across runs, and download JSON/Markdown briefs.

### Generate Required Sample Runs

```bash
uv run python scripts/generate_samples.py
```

Writes both sample runs (`clear_data_analyst_bangalore/` and `ambiguous_engineer_texas/`) into `samples/`.

### Run Automated Tests & Lint

```bash
uv run pytest -v
uv run ruff check src tests app.py scripts
```

## Docker & Vercel Deployment

### Docker
```bash
docker build -t talent-market-scout .
docker run -p 8000:8000 --env-file .env talent-market-scout
```

### Vercel Serverless (`vercel.json` + `requirements.txt`)
The FastAPI app in `app.py` exports an HMAC-signed `checkpoint_token` whenever an `interrupt()` pause occurs so `MemorySaver` resumes cleanly even across stateless Vercel serverless invocations:

```bash
vercel login
vercel --prod
```

Configure `GEMINI_API_KEY` (plus `GEMINI_MODEL=gemini-3.5-flash-lite`), `ADZUNA_APP_ID`, and `ADZUNA_APP_KEY` in Vercel Project Settings -> Environment Variables.

## Known Limitations

- **Adzuna snippet truncation**: Adzuna search responses return truncated description snippets (~500–1,000 chars), so niche secondary skills buried deep in a full JD may be undercounted.
- **Predicted salaries**: Adzuna includes ML-predicted pay (`salary_is_predicted="1"`) on some listings; these are included in quantiles to preserve coverage and explicitly flagged in `compensation.notes`.
- **Static reference FX rates**: Multi-currency normalization uses static reference FX multipliers rather than live daily FX feeds.
- **In-memory checkpointing**: Default `MemorySaver` keeps paused thread state in memory (a process restart clears mid-pause threads unless swapped for `SqliteSaver`/`PostgresSaver`). User preferences persist to `.talent_scout_memory.json` alongside `InMemoryStore`.
