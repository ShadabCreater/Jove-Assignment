# Sample Runs

This folder holds the two required real-API sample runs:

1. `clear_data_analyst_bangalore/` — a clear hiring request (`"Data Analyst, Bangalore"`) that skips the Step 2 clarifying pause.
2. `ambiguous_engineer_texas/` — an ambiguous hiring request (`"Engineer, Texas"`) that pauses at Step 2 (`interrupt()`), records 1–3 targeted questions, and resumes via `Command(resume=...)`.

Once your `.env` contains an LLM API key (e.g. `GEMINI_API_KEY`) and Jobs API keys (`ADZUNA_APP_ID` + `ADZUNA_APP_KEY`), generate both real sample folders in one command:

```bash
uv run python scripts/generate_samples.py
```
