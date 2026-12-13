"""End-to-end LangGraph integration tests covering HITL pauses, Send batching, retries, and Store."""

from __future__ import annotations

import json
from typing import Any

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command
from pydantic import BaseModel

import app as web_app
from talent_scout.config import Settings
from talent_scout.graph import build_scout_graph, create_initial_state
from talent_scout.schemas import (
    BatchExtraction,
    BatchPostingAnnotation,
    BriefRecommendations,
    ClarificationAssessment,
    ClarificationMerge,
    HiringOutlook,
    JobPosting,
    MarketBrief,
    MarketInsight,
    MarketMetrics,
    RunNotes,
    SearchPlan,
)


class FakeScoutChatModel:
    """Deterministic fake chat model implementing bind_tools and with_structured_output."""

    def __init__(self, *, unclear_queries: set[str] | None = None):
        self.unclear_queries = {q.lower() for q in (unclear_queries or {"engineer, texas"})}

    def bind_tools(self, tools: list[Any]):
        def _tool_turn(messages: list[Any]) -> AIMessage:
            # If last message is already a ToolMessage, wrap up without more tool calls.
            last_msg = messages[-1]
            if last_msg.type == "tool":
                return AIMessage(content="Fetched postings via search_jobs.")

            payload = json.loads(messages[-1].content)
            plan = payload["search_plan"]
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {
                            "query": plan["title_variants"][0],
                            "location": plan["location"],
                            "country_code": plan["country_code"],
                            "page": 1,
                            "results_per_page": min(plan["target_postings"], 50),
                            "max_days_old": plan["date_range_days"],
                        },
                        "id": "call_1",
                        "type": "tool_call",
                    }
                ],
            )

        return RunnableLambda(_tool_turn)

    def with_structured_output(self, schema: type[BaseModel]):
        def _structured_turn(messages: list[Any]) -> BaseModel:
            raw = messages[-1].content

            if schema is ClarificationAssessment:
                data = json.loads(raw)
                q_lower = data["raw_query"].strip().lower()
                if q_lower in self.unclear_queries:
                    return ClarificationAssessment(
                        is_clear=False,
                        ambiguity_reasons=["'Engineer' lacks a specific discipline; 'Texas' spans multiple metros."],
                        questions=[
                            "Which engineering discipline are you hiring for (e.g. Software, Mechanical, Civil)?",
                            "Are you targeting all of Texas or a specific metro like Austin or Dallas?",
                        ],
                        role="Engineer",
                        location="Texas",
                        country_code="us",
                        currency=data.get("currency") or "USD",
                    )
                return ClarificationAssessment(
                    is_clear=True,
                    questions=[],
                    role="Data Analyst",
                    location="Bangalore",
                    country_code="in",
                    currency=data.get("currency") or "INR",
                )

            if schema is ClarificationMerge:
                data = json.loads(raw)
                joined = " ".join(data["user_answers"]).lower()
                vague = "anything" in joined or "not sure" in joined
                return ClarificationMerge(
                    role="Software Engineer",
                    location="Austin, Texas" if "austin" in joined else "Texas",
                    country_code="us",
                    seniority="Senior" if "senior" in joined else None,
                    work_mode="remote" if "remote" in joined else "hybrid",
                    currency="GBP" if "gbp" in joined else (data.get("current_currency") or "USD"),
                    answer_was_vague=vague,
                    assumptions_made=(
                        ["User gave a broad answer; defaulted to Software Engineer across Texas."]
                        if vague
                        else []
                    ),
                )

            if schema is SearchPlan:
                data = json.loads(raw)
                if "current_plan" in data:
                    cur = data["current_plan"]
                    retry_num = data["retry_number"]
                    return SearchPlan(
                        title_variants=[cur["title_variants"][0], "Analytics Specialist"],
                        location="India" if retry_num == 2 else cur["location"],
                        country_code=cur["country_code"],
                        date_range_days=60 if retry_num == 1 else 90,
                        target_postings=cur["target_postings"],
                        rationale=f"Broadened search pass #{retry_num}.",
                    )
                return SearchPlan(
                    title_variants=[data["role"], f"Senior {data['role']}"],
                    location=data["location"],
                    country_code=data["country_code"],
                    date_range_days=30,
                    target_postings=60,
                    work_mode=data.get("work_mode"),
                    seniority=data.get("seniority"),
                    rationale="Targeted title variants in primary location.",
                )

            if schema is BatchExtraction:
                # Extract batch index and postings JSON from prompt
                marker = "Postings JSON:\n"
                postings_json = raw.split(marker, 1)[1]
                rows = json.loads(postings_json)
                b_idx = 0
                for line in raw.splitlines():
                    if line.startswith("Batch index: "):
                        b_idx = int(line.split(": ", 1)[1])
                        break
                anns = [
                    BatchPostingAnnotation(
                        posting_id=r["posting_id"],
                        is_relevant=True,
                        skills=["SQL", "Postgres", "Python"],
                    )
                    for r in rows
                ]
                return BatchExtraction(batch_index=b_idx, annotations=anns)

            if schema is MarketBrief:
                data = json.loads(raw)
                metrics = MarketMetrics.model_validate(data["metrics"])
                run_notes = RunNotes.model_validate(data["run_notes"])
                return MarketBrief(
                    role=data["role"],
                    location=data["location"],
                    generated_at=data["generated_at"],
                    summary=(
                        f"Market brief for {data['role']} in {data['location']} covering "
                        f"{metrics.relevant_postings_count} postings."
                    ),
                    insights=[
                        MarketInsight(
                            category="Demand",
                            finding=f"Found {metrics.relevant_postings_count} active postings.",
                            confidence="High",
                            evidence_postings=metrics.relevant_postings_count,
                            confidence_rationale="Threshold check",
                        ),
                        MarketInsight(
                            category="Compensation",
                            finding=f"Pay disclosure is {metrics.compensation.disclosure_share_pct}%.",
                            confidence="High",
                            evidence_postings=metrics.compensation.disclosed_count,
                            confidence_rationale="Threshold check",
                        ),
                        MarketInsight(
                            category="Skills",
                            finding="SQL, PostgreSQL, and Python lead demand.",
                            confidence="High",
                            evidence_postings=metrics.relevant_postings_count,
                            confidence_rationale="Threshold check",
                        ),
                    ],
                    recommendations=BriefRecommendations(
                        suggested_job_title=data["role"],
                        salary_band="Competitive market band",
                        top_skills_to_lead=["SQL", "PostgreSQL", "Python"],
                        sourcing_notes="Highlight core analytical stack in the opening paragraph.",
                    ),
                    hiring_outlook=HiringOutlook(
                        rating="Competitive",
                        one_line_reason="Healthy multi-employer demand for core analytical skills.",
                    ),
                    metrics=metrics,
                    run_notes=run_notes,
                )

            raise TypeError(f"Unexpected schema: {schema}")

        return RunnableLambda(_structured_turn)


def _make_fake_jobs_tool(postings_factory):
    @tool("search_jobs")
    def fake_search_jobs(
        query: str,
        location: str | None = None,
        country_code: str = "us",
        page: int = 1,
        results_per_page: int = 50,
        max_days_old: int | None = 30,
    ) -> str:
        """Mock search_jobs tool returning deterministic postings."""
        postings = postings_factory(query, location, country_code, max_days_old)
        return json.dumps(
            {
                "ok": True,
                "source": "adzuna",
                "total_available": len(postings),
                "postings": [p.model_dump() for p in postings],
            }
        )

    return fake_search_jobs


def _sample_postings(count: int, currency: str = "INR", country: str = "in") -> list[JobPosting]:
    base_pay = 1_200_000 if currency == "INR" else 130_000
    return [
        JobPosting(
            posting_id=f"job-{i}",
            title=f"Data Analyst - Team {i}" if country == "in" else f"Software Engineer - Team {i}",
            company=f"Company {i % 6}",
            location="Bangalore" if country == "in" else "Austin, TX",
            country_code=country,
            created_at="2026-06-01T00:00:00Z",
            salary_min=base_pay + i * 1000,
            salary_max=base_pay + 200_000 + i * 1000,
            salary_currency=currency,
            salary_period="annual",
            url=f"https://jobs.example/{i}",
        )
        for i in range(count)
    ]


def test_clear_request_skips_clarification_and_produces_brief(tmp_path):
    cfg = Settings(store_file_path=str(tmp_path / "store.json"), min_postings_threshold=10)
    jobs_tool = _make_fake_jobs_tool(lambda *args: _sample_postings(20, "INR", "in"))
    graph = build_scout_graph(
        settings=cfg,
        llm=FakeScoutChatModel(),
        fallback_llm=None,
        jobs_tool=jobs_tool,
        checkpointer=MemorySaver(),
        store=InMemoryStore(),
    )

    result = graph.invoke(
        create_initial_state("Data Analyst, Bangalore"),
        config={"configurable": {"thread_id": "t-clear"}},
    )
    assert "__interrupt__" not in result
    assert result["brief_json"]["metrics"]["relevant_postings_count"] == 20
    # 20 relevant postings -> Medium confidence (10-29) enforced by _calibrate_confidence
    assert result["brief_json"]["insights"][0]["confidence"] == "Medium"
    assert "Data Analyst" in result["brief_markdown"]


def test_ambiguous_request_pauses_and_resumes_on_same_thread(tmp_path):
    cfg = Settings(store_file_path=str(tmp_path / "store.json"), min_postings_threshold=5)
    jobs_tool = _make_fake_jobs_tool(lambda *args: _sample_postings(15, "USD", "us"))
    graph = build_scout_graph(
        settings=cfg,
        llm=FakeScoutChatModel(),
        fallback_llm=None,
        jobs_tool=jobs_tool,
        checkpointer=MemorySaver(),
        store=InMemoryStore(),
    )

    config = {"configurable": {"thread_id": "t-ambig"}}
    paused = graph.invoke(create_initial_state("Engineer, Texas"), config=config)
    assert "__interrupt__" in paused
    intr = paused["__interrupt__"][0].value
    assert intr["type"] == "clarification"
    assert 1 <= len(intr["questions"]) <= 3

    resumed = graph.invoke(
        Command(resume={"answers": ["Software Engineer", "Austin, Texas"]}),
        config=config,
    )
    assert "__interrupt__" not in resumed
    brief = resumed["brief_json"]
    assert brief["location"] == "Austin, Texas"
    assert len(brief["run_notes"]["questions_asked"]) == 2
    assert brief["run_notes"]["answers_given"] == ["Software Engineer", "Austin, Texas"]


def test_vague_answer_does_not_loop_and_records_assumption(tmp_path):
    cfg = Settings(store_file_path=str(tmp_path / "store.json"), min_postings_threshold=5)
    jobs_tool = _make_fake_jobs_tool(lambda *args: _sample_postings(10, "USD", "us"))
    graph = build_scout_graph(
        settings=cfg,
        llm=FakeScoutChatModel(),
        fallback_llm=None,
        jobs_tool=jobs_tool,
        checkpointer=MemorySaver(),
        store=InMemoryStore(),
    )

    config = {"configurable": {"thread_id": "t-vague"}}
    graph.invoke(create_initial_state("Engineer, Texas"), config=config)
    resumed = graph.invoke(Command(resume="anything works"), config=config)
    assert "__interrupt__" not in resumed
    assert any("broad" in a.lower() for a in resumed["brief_json"]["run_notes"]["assumptions"])


def test_broaden_search_stops_after_two_retries(tmp_path):
    calls = {"n": 0}

    def low_volume_factory(*args):
        calls["n"] += 1
        return _sample_postings(2, "INR", "in") if calls["n"] == 1 else []

    cfg = Settings(store_file_path=str(tmp_path / "store.json"), min_postings_threshold=15)
    graph = build_scout_graph(
        settings=cfg,
        llm=FakeScoutChatModel(),
        fallback_llm=None,
        jobs_tool=_make_fake_jobs_tool(low_volume_factory),
        checkpointer=MemorySaver(),
        store=InMemoryStore(),
    )

    res = graph.invoke(
        create_initial_state("Data Analyst, Bangalore"),
        config={"configurable": {"thread_id": "t-retry"}},
    )
    assert res["brief_json"]["run_notes"]["search_retries_used"] == 2
    assert res["brief_json"]["metrics"]["relevant_postings_count"] == 2
    assert res["brief_json"]["insights"][0]["confidence"] == "Low"


def test_over_200_postings_splits_via_send_api(tmp_path):
    cfg = Settings(
        store_file_path=str(tmp_path / "store.json"),
        batch_size=50,
        min_postings_threshold=10,
    )
    graph = build_scout_graph(
        settings=cfg,
        llm=FakeScoutChatModel(),
        fallback_llm=None,
        jobs_tool=_make_fake_jobs_tool(lambda *args: _sample_postings(225, "INR", "in")),
        checkpointer=MemorySaver(),
        store=InMemoryStore(),
    )

    res = graph.invoke(
        create_initial_state("Data Analyst, Bangalore"),
        config={"configurable": {"thread_id": "t-225"}},
    )
    metrics = res["brief_json"]["metrics"]
    assert metrics["relevant_postings_count"] == 225
    assert metrics["batches_processed"] == 5
    # Verify skill normalization + once-per-posting across all 225 postings
    skill_counts = {s["skill"]: s["posting_count"] for s in metrics["top_skills"]}
    assert skill_counts["PostgreSQL"] == 225
    assert res["brief_json"]["insights"][0]["confidence"] == "High"


def test_second_pause_plan_approval_and_long_term_store(tmp_path):
    store = InMemoryStore()
    cfg = Settings(store_file_path=str(tmp_path / "store.json"), min_postings_threshold=5)
    graph = build_scout_graph(
        settings=cfg,
        llm=FakeScoutChatModel(),
        fallback_llm=None,
        jobs_tool=_make_fake_jobs_tool(lambda *args: _sample_postings(15, "USD", "us")),
        checkpointer=MemorySaver(),
        store=store,
    )

    # Run 1: Ambiguous + user specifies GBP + enables 2nd HITL pause for plan approval
    c1 = {"configurable": {"thread_id": "t-pref-1"}}
    p1 = graph.invoke(
        create_initial_state("Engineer, Texas", user_id="alice", require_plan_approval=True),
        config=c1,
    )
    assert p1["__interrupt__"][0].value["type"] == "clarification"

    p2 = graph.invoke(
        Command(resume={"answers": ["Software Engineer, Austin, remote, GBP"]}),
        config=c1,
    )
    assert p2["__interrupt__"][0].value["type"] == "plan_approval"

    done1 = graph.invoke(
        Command(
            resume={
                "approved": True,
                "search_plan": {"title_variants": ["Staff Backend Engineer"], "date_range_days": 45},
            }
        ),
        config=c1,
    )
    assert done1["brief_json"]["metrics"]["compensation"]["currency"] == "GBP"

    # Run 2 for same user_id='alice' should inherit saved GBP currency from LangGraph Store!
    c2 = {"configurable": {"thread_id": "t-pref-2"}}
    done2 = graph.invoke(
        create_initial_state("Data Analyst, Bangalore", user_id="alice"),
        config=c2,
    )
    assert done2["brief_json"]["metrics"]["compensation"]["currency"] == "GBP"


def test_zero_postings_api_error_graceful_completion(tmp_path):
    @tool("search_jobs")
    def failing_tool(
        query: str,
        location: str | None = None,
        country_code: str = "us",
        page: int = 1,
        results_per_page: int = 50,
        max_days_old: int | None = 30,
    ) -> str:
        """Mock failing search_jobs tool returning an authentication error."""
        return json.dumps(
            {
                "ok": False,
                "source": "adzuna",
                "error": "Adzuna authentication failed (HTTP 401).",
                "postings": [],
            }
        )

    cfg = Settings(store_file_path=str(tmp_path / "store.json"))
    graph = build_scout_graph(
        settings=cfg,
        llm=FakeScoutChatModel(),
        fallback_llm=None,
        jobs_tool=failing_tool,
        checkpointer=MemorySaver(),
        store=InMemoryStore(),
    )
    res = graph.invoke(
        create_initial_state("Data Analyst, Bangalore"),
        config={"configurable": {"thread_id": "t-zero"}},
    )
    assert res["brief_json"]["metrics"]["relevant_postings_count"] == 0
    assert any("authentication failed" in w.lower() for w in res["brief_json"]["run_notes"]["warnings"])


def test_web_api_endpoints_with_hitl(monkeypatch, tmp_path):
    cfg = Settings(
        gemini_api_key="fake-key",
        store_file_path=str(tmp_path / "web_store.json"),
        min_postings_threshold=5,
    )
    fake_graph = build_scout_graph(
        settings=cfg,
        llm=FakeScoutChatModel(),
        fallback_llm=None,
        jobs_tool=_make_fake_jobs_tool(lambda *args: _sample_postings(12, "USD", "us")),
        checkpointer=MemorySaver(),
        store=InMemoryStore(),
    )
    monkeypatch.setattr(web_app, "get_settings", lambda: cfg)
    monkeypatch.setattr(web_app, "get_graph", lambda: fake_graph)

    client = TestClient(web_app.app)
    r1 = client.post("/api/runs", json={"raw_query": "Engineer, Texas", "user_id": "web-u1"})
    assert r1.status_code == 200
    body1 = r1.json()
    assert body1["status"] == "interrupted"
    tid = body1["thread_id"]

    r2 = client.post(
        f"/api/runs/{tid}/resume",
        json={"resume_payload": {"answers": ["Software Engineer", "Austin, TX"]}},
    )
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["status"] == "completed"
    assert body2["brief_json"]["metrics"]["relevant_postings_count"] == 12


def test_structured_output_retries_and_uses_fallback_model():
    from talent_scout.config import invoke_structured

    class BrokenPrimary:
        def with_structured_output(self, schema):
            return RunnableLambda(lambda _: (_ for _ in ()).throw(ValueError("Malformed JSON")))

    backup = FakeScoutChatModel()
    out = invoke_structured(
        BrokenPrimary(),  # type: ignore[arg-type]
        ClarificationAssessment,
        [HumanMessage(content=json.dumps({"raw_query": "Data Analyst, Bangalore"}))],
        fallback_llm=backup,  # type: ignore[arg-type]
        max_attempts=2,
    )
    assert out.is_clear is True
    assert out.role == "Data Analyst"


def test_web_api_cold_serverless_checkpoint_resume(monkeypatch, tmp_path):
    cfg = Settings(
        gemini_api_key="fake-key",
        store_file_path=str(tmp_path / "cold_store.json"),
        min_postings_threshold=5,
    )
    graph_instance_1 = build_scout_graph(
        settings=cfg,
        llm=FakeScoutChatModel(),
        fallback_llm=None,
        jobs_tool=_make_fake_jobs_tool(lambda *args: _sample_postings(10, "USD", "us")),
        checkpointer=MemorySaver(),
        store=InMemoryStore(),
    )
    # Completely fresh empty MemorySaver simulating a separate serverless invocation
    graph_instance_2 = build_scout_graph(
        settings=cfg,
        llm=FakeScoutChatModel(),
        fallback_llm=None,
        jobs_tool=_make_fake_jobs_tool(lambda *args: _sample_postings(10, "USD", "us")),
        checkpointer=MemorySaver(),
        store=InMemoryStore(),
    )

    monkeypatch.setattr(web_app, "get_settings", lambda: cfg)
    monkeypatch.setattr(web_app, "get_graph", lambda: graph_instance_1)

    client = TestClient(web_app.app)
    r1 = client.post("/api/runs", json={"raw_query": "Engineer, Texas", "user_id": "cold-u1"})
    assert r1.status_code == 200
    body1 = r1.json()
    assert body1["status"] == "interrupted"
    assert body1["checkpoint_token"]

    # Switch to cold empty instance for /resume
    monkeypatch.setattr(web_app, "get_graph", lambda: graph_instance_2)
    r2 = client.post(
        f"/api/runs/{body1['thread_id']}/resume",
        json={
            "resume_payload": {"answers": ["Software Engineer", "Austin, TX"]},
            "checkpoint_token": body1["checkpoint_token"],
            "user_id": "cold-u1",
        },
    )
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["status"] == "completed"
    assert body2["brief_json"]["metrics"]["relevant_postings_count"] == 10


def test_work_mode_validator_normalizes_variants():
    m1 = ClarificationMerge(role="Engineer", location="Austin", work_mode="Hybrid or Remote")
    m2 = ClarificationMerge(role="Engineer", location="Austin", work_mode="On-site")
    m3 = ClarificationMerge(role="Engineer", location="Austin", work_mode="Work from home")
    assert m1.work_mode == "any"
    assert m2.work_mode == "onsite"
    assert m3.work_mode == "remote"
