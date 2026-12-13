"""Generate the two required real-API sample runs into samples/."""

from __future__ import annotations

import uuid
from pathlib import Path

from langgraph.types import Command

from talent_scout.config import get_runtime_health, get_settings
from talent_scout.formatters import save_sample_outputs
from talent_scout.graph import build_scout_graph, create_initial_state


def main() -> int:
    health = get_runtime_health()
    if not health["llm_configured"]:
        raise SystemExit(
            "Cannot generate real sample runs without an LLM API key in .env "
            "(e.g., GEMINI_API_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY)."
        )

    settings = get_settings()
    graph = build_scout_graph(settings)

    # Sample 1: Clear request that skips the Step 2 clarifying pause
    clear_thread = f"sample-clear-{uuid.uuid4().hex[:6]}"
    print("Running Sample 1 (clear request): 'Data Analyst, Bangalore'...")
    res1 = graph.invoke(
        create_initial_state("Data Analyst, Bangalore", user_id="sample-runner"),
        config={"configurable": {"thread_id": clear_thread}},
    )
    if res1.get("__interrupt__"):
        raise RuntimeError(f"Expected clear path, but interrupted: {res1['__interrupt__']}")

    save_sample_outputs(
        Path("samples/clear_data_analyst_bangalore"),
        brief_json=res1["brief_json"],
        brief_markdown=res1["brief_markdown"],
        questions_asked=res1.get("clarifying_questions"),
        answers_given=res1.get("clarifying_answers"),
    )
    print("Saved samples/clear_data_analyst_bangalore/")

    # Sample 2: Ambiguous request that triggers Step 2 clarifying pause and resumes
    ambig_thread = f"sample-ambig-{uuid.uuid4().hex[:6]}"
    print("Running Sample 2 (ambiguous request): 'Engineer, Texas'...")
    res2 = graph.invoke(
        create_initial_state("Engineer, Texas", user_id="sample-runner"),
        config={"configurable": {"thread_id": ambig_thread}},
    )
    if not res2.get("__interrupt__"):
        raise RuntimeError("Expected ambiguous request 'Engineer, Texas' to trigger clarifying pause.")

    questions = res2["__interrupt__"][0].value.get("questions", [])
    print(f"Paused with {len(questions)} clarifying question(s): {questions}")

    def _answer_for_question(q: str) -> str:
        ql = q.lower()
        if any(k in ql for k in ("city", "metro", "where", "location", "state", "region", "area")):
            return "Austin, Texas metro area"
        if any(k in ql for k in ("seniority", "level", "experience", "remote", "mode", "currency")):
            return "Mid-to-Senior level, Hybrid, USD"
        if any(k in ql for k in ("discipline", "type", "specialty", "kind", "engineering role", "role")):
            return "Software Engineer (Backend / Cloud)"
        return "Software Engineer in Austin, Texas (Mid-Senior, Hybrid, USD)"

    canned_answers = [_answer_for_question(q) for q in questions]
    res2_final = graph.invoke(
        Command(resume={"answers": canned_answers}),
        config={"configurable": {"thread_id": ambig_thread}},
    )

    save_sample_outputs(
        Path("samples/ambiguous_engineer_texas"),
        brief_json=res2_final["brief_json"],
        brief_markdown=res2_final["brief_markdown"],
        questions_asked=res2_final.get("clarifying_questions"),
        answers_given=res2_final.get("clarifying_answers"),
    )
    print("Saved samples/ambiguous_engineer_texas/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
