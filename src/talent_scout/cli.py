"""Interactive CLI entrypoint for the Talent Market Scout Agent."""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

from langgraph.types import Command
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from talent_scout.config import get_runtime_health, get_settings
from talent_scout.formatters import save_sample_outputs
from talent_scout.graph import build_scout_graph, create_initial_state

console = Console()


def _prompt_clarification(payload: dict) -> dict:
    questions = payload.get("questions") or []
    reasons = payload.get("ambiguity_reasons") or []

    lines = []
    if reasons:
        lines.append("Why clarification is needed: " + "; ".join(reasons))
        lines.append("")
    for idx, q in enumerate(questions, start=1):
        lines.append(f"{idx}. {q}")

    console.print(
        Panel(
            "\n".join(lines),
            title="[bold yellow]Agent Paused — Clarifying Questions (Step 2 HITL)[/bold yellow]",
            border_style="yellow",
        )
    )

    answers: list[str] = []
    for idx, q in enumerate(questions, start=1):
        ans = console.input(f"[bold cyan]Answer {idx}[/bold cyan] ({q}): ").strip()
        answers.append(ans or "No specific preference")
    return {"answers": answers}


def _prompt_plan_approval(payload: dict) -> dict:
    plan = payload.get("search_plan") or {}
    console.print(
        Panel(
            json.dumps(plan, indent=2),
            title="[bold magenta]Agent Paused — Approve or Edit Search Plan[/bold magenta]",
            border_style="magenta",
        )
    )
    choice = console.input(
        "[bold cyan]Press Enter to approve[/bold cyan], or type comma-separated title variants to override: "
    ).strip()
    if not choice:
        return {"approved": True}

    variants = [v.strip() for v in choice.split(",") if v.strip()]
    loc_override = console.input(
        f"[bold cyan]Location[/bold cyan] (Enter to keep '{plan.get('location')}'): "
    ).strip()
    updated = {**plan, "title_variants": variants or plan.get("title_variants", [])}
    if loc_override:
        updated["location"] = loc_override
    return {"approved": True, "search_plan": updated}


def run_interactive(args: argparse.Namespace) -> int:
    """Run the LangGraph agent interactively in the terminal with HITL pause/resume."""
    health = get_runtime_health()
    if not health["llm_configured"]:
        console.print(
            Panel(
                "No LLM API key detected in `.env`.\n"
                "Copy `.env.example` to `.env` and add `GEMINI_API_KEY` "
                "(free at https://aistudio.google.com/apikey), `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY`.",
                title="[bold red]Configuration Required[/bold red]",
                border_style="red",
            )
        )
        return 2

    if not health["adzuna_configured"]:
        console.print(
            "[yellow]Notice:[/yellow] ADZUNA_APP_ID / ADZUNA_APP_KEY not found in .env. "
            "Will fall back to keyless public job boards if enabled."
        )

    query = args.query
    if not query:
        query = console.input("[bold green]Enter hiring request[/bold green] (e.g. 'Data Analyst, Bangalore'): ").strip()
    if not query:
        console.print("[red]Error:[/red] A hiring request is required.")
        return 1

    graph = build_scout_graph(get_settings())
    thread_id = args.thread_id or f"cli-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = create_initial_state(
        raw_query=query,
        user_id=args.user_id,
        role=args.role,
        location=args.location,
        seniority=args.seniority,
        work_mode=args.work_mode,
        currency=args.currency,
        require_plan_approval=args.approve_plan,
    )

    console.print(f"[dim]Running Talent Market Scout (thread_id={thread_id})...[/dim]")
    result = graph.invoke(initial_state, config=config)

    while result.get("__interrupt__"):
        interrupt_val = result["__interrupt__"][0].value
        itype = interrupt_val.get("type") if isinstance(interrupt_val, dict) else None
        if itype == "clarification":
            resume_data = _prompt_clarification(interrupt_val)
        elif itype == "plan_approval":
            resume_data = _prompt_plan_approval(interrupt_val)
        else:
            raw_ans = console.input(f"Agent paused with prompt {interrupt_val!r}: ").strip()
            resume_data = raw_ans

        result = graph.invoke(Command(resume=resume_data), config=config)

    brief_md = result.get("brief_markdown") or ""
    brief_json = result.get("brief_json") or {}

    console.print()
    console.print(Markdown(brief_md))

    if args.output_dir:
        saved = save_sample_outputs(
            Path(args.output_dir),
            brief_json=brief_json,
            brief_markdown=brief_md,
            questions_asked=result.get("clarifying_questions"),
            answers_given=result.get("clarifying_answers"),
        )
        console.print(
            f"\n[green]Saved outputs:[/green] {saved['markdown']}, {saved['json']}, {saved['clarification']}"
        )

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="talent-scout",
        description="Human-in-the-loop Talent Market Scout Agent (LangGraph + LangChain)",
    )
    parser.add_argument("query", nargs="?", help="Hiring request, e.g. 'Data Analyst, Bangalore'")
    parser.add_argument("--user-id", default="default", help="User ID for LangGraph Store preferences")
    parser.add_argument("--role", default=None, help="Optional explicit role")
    parser.add_argument("--location", default=None, help="Optional explicit location")
    parser.add_argument("--seniority", default=None, help="Optional seniority")
    parser.add_argument("--work-mode", default=None, choices=["remote", "hybrid", "onsite", "any"])
    parser.add_argument("--currency", default=None, help="Preferred reporting currency (e.g. INR, USD)")
    parser.add_argument(
        "--approve-plan",
        action="store_true",
        help="Enable second HITL pause to review/edit the search plan before fetching",
    )
    parser.add_argument("--thread-id", default=None, help="Optional LangGraph thread_id")
    parser.add_argument("--output-dir", default=None, help="Directory to save brief.json and brief.md")
    parser.add_argument("--health", action="store_true", help="Print runtime API configuration status")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.health:
        print(json.dumps(get_runtime_health(), indent=2))
        return 0
    return run_interactive(args)


if __name__ == "__main__":
    sys.exit(main())
