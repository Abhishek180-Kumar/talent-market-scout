"""
Offline tests for the Talent Market Scout Agent.

They run the real LangGraph graph, but replace the two external services:
  - the LLM  -> FakeLLM (returns canned structured output and tool calls)
  - Adzuna   -> a fake requests.get that returns canned postings

So you can verify the graph logic (pause, resume, routing, retries, dedupe,
stats, brief) without any API keys or network access.

Run:  python -m pytest -q tests/     (or: python tests/test_agent_offline.py)
"""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

# Make the project root importable and give the module a dummy key so
# ChatAnthropic can be constructed (no real call is ever made).
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("ANTHROPIC_API_KEY", "dummy-for-tests")

import scout_agent as sa  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402


# ---------------------------------------------------------------------------
# Fake LLM
# ---------------------------------------------------------------------------
class FakeStructured:
    def __init__(self, model_cls, script):
        self.model_cls = model_cls
        self.script = script

    def invoke(self, messages):
        return self.script(self.model_cls, messages)


class FakeLLM:
    """Routes structured-output calls by the Pydantic model requested."""

    def __init__(self, needs_clarification: bool):
        self.needs_clarification = needs_clarification
        self.clarity_calls = 0

    def with_structured_output(self, model_cls):
        return FakeStructured(model_cls, self._respond)

    def bind_tools(self, tools):
        outer = self

        class _Bound:
            def invoke(self_inner, messages):
                # The "model decides" step: call search_jobs for two title variants.
                return AIMessage(content="", tool_calls=[
                    {"name": "search_jobs", "id": "c1", "args": {"title": "Data Analyst", "location": "Bangalore"}},
                    {"name": "search_jobs", "id": "c2", "args": {"title": "Business Analyst", "location": "Bangalore"}},
                ])

        return _Bound()

    def _respond(self, model_cls, messages):
        name = model_cls.__name__
        if name == "ClarityCheck":
            self.clarity_calls += 1
            if self.needs_clarification:
                return sa.ClarityCheck(
                    needs_clarification=True,
                    questions=["Which city or the whole state?", "Full-time or contract?"],
                )
            return sa.ClarityCheck(needs_clarification=False, questions=[])
        if name == "SearchPlan":
            return sa.SearchPlan(
                title_variants=["Data Analyst", "Business Analyst"],
                location="Bangalore",
                max_days_old=30,
            )
        if name == "SkillsForBatch":
            # Count postings in the batch from the human message, return one skill list each.
            text = messages[-1].content
            n = text.count("\n[") + (1 if text.startswith("[") else 0)
            skills = [["Python", "SQL", "Postgres"], ["SQL", "Power BI"], ["Excel", "PostgreSQL"]]
            return sa.SkillsForBatch(skills_per_posting=[skills[i % 3] for i in range(n)])
        if name == "BriefText":
            return sa.BriefText(
                summary="The Bangalore market for data analysts is active with steady demand.",
                recommended_title="Data Analyst",
                lead_skills=["SQL", "Python", "Power BI"],
                hiring_outlook="Competitive",
                outlook_reason="Many employers hire for the same profile.",
            )
        raise AssertionError(f"unexpected model {name}")


def fake_adzuna_factory(n_postings: int, duplicate_every: int = 0):
    """Returns a fake requests.get that yields n_postings jobs, optionally with duplicates."""

    def fake_get(url, params=None, timeout=None):
        results = []
        for i in range(n_postings):
            job_id = str(i)
            if duplicate_every and i % duplicate_every == 0 and i > 0:
                job_id = "0"  # force a duplicate id
            results.append({
                "id": job_id,
                "title": f"{params['what']} role {i}",
                "company": {"display_name": f"Company {i % 4}"},
                "location": {"display_name": "Bangalore"},
                "created": "2026-12-01T10:00:00Z",
                "salary_min": 600000 + i * 1000,
                "salary_max": 900000 + i * 1000 if i % 3 else None,
                "description": "Need Python, SQL and Postgres experience.",
                "redirect_url": f"https://example.com/{i}",
            })
        return SimpleNamespace(
            status_code=200,
            raise_for_status=lambda: None,
            json=lambda: {"results": results},
        )

    return fake_get


def install(fake_llm, n_postings, duplicate_every=0):
    sa.llm = fake_llm
    sa.requests.get = fake_adzuna_factory(n_postings, duplicate_every)
    os.environ["ADZUNA_APP_ID"] = "test-id"
    os.environ["ADZUNA_APP_KEY"] = "test-key"
    sa.ADZUNA_APP_ID = "test-id"
    sa.ADZUNA_APP_KEY = "test-key"


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_clear_request_skips_pause_and_produces_brief():
    install(FakeLLM(needs_clarification=False), n_postings=20)
    brief = sa.run("Data Analyst", "Bangalore", thread_id="t-clear", ask=lambda _: 1 / 0)
    assert brief["role"] == "Data Analyst"
    assert brief["hiring_outlook"] in {"Favourable", "Competitive", "Hard to fill"}
    assert not any("User answer" in n for n in brief["run_notes"]), "clear request must not pause"
    assert brief["insights"], "brief must contain insights"
    for ins in brief["insights"]:
        assert ins["confidence"] in {"High", "Medium", "Low"}


def test_ambiguous_request_pauses_and_resumes_with_answer():
    install(FakeLLM(needs_clarification=True), n_postings=20)
    asked = []

    def ask(prompt):
        asked.append(prompt)
        return "Only Bangalore city, full-time"

    brief = sa.run("Engineer", "Texas", thread_id="t-amb", ask=ask)
    assert len(asked) == 1, "the graph should pause exactly once"
    assert any("Only Bangalore city" in n for n in brief["run_notes"]), "answer must reach run notes"
    assert any("Which city" in n for n in brief["run_notes"]), "questions must be recorded"


def test_skills_merge_aliases_and_counts_once_per_posting():
    install(FakeLLM(needs_clarification=False), n_postings=10)
    result = sa.graph.invoke(
        {"role": "Data Analyst", "location": "Bangalore", "details": ""},
        {"configurable": {"thread_id": "t-skills"}},
    )
    skills = dict(result["stats"]["top_skills"])
    # "Postgres" and "PostgreSQL" must merge into one entry.
    assert "Postgres" not in skills
    assert "PostgreSQL" in skills


def test_duplicates_are_removed():
    install(FakeLLM(needs_clarification=False), n_postings=12, duplicate_every=3)
    result = sa.graph.invoke(
        {"role": "Data Analyst", "location": "Bangalore", "details": ""},
        {"configurable": {"thread_id": "t-dupes"}},
    )
    ids = [p["id"] for p in result["postings"]]
    assert len(ids) == len(set(ids)), "postings must be deduplicated by id"


def test_too_few_postings_triggers_broaden_then_stops_after_two_retries():
    install(FakeLLM(needs_clarification=False), n_postings=2)  # below TARGET_POSTINGS
    result = sa.graph.invoke(
        {"role": "Data Analyst", "location": "Bangalore", "details": ""},
        {"configurable": {"thread_id": "t-retry"}},
    )
    assert result["retries"] == sa.MAX_RETRIES, "must broaden exactly MAX_RETRIES times"
    assert result["plan"]["max_days_old"] > 30, "date window must have widened"
    assert any("broadened" in n for n in result["brief"]["run_notes"]) or any(
        "broadened" in n for n in result["run_notes"]
    )
    assert result["brief"]["run_notes"], "brief must say the data was thin"


def test_no_postings_does_not_crash():
    install(FakeLLM(needs_clarification=False), n_postings=0)
    brief = sa.run("Niche Role", "Tiny Town", thread_id="t-empty", ask=lambda _: "")
    assert brief["hiring_outlook"] == "Hard to fill"
    assert "No relevant postings" in brief["summary"]


def test_api_errors_are_handled_not_raised():
    install(FakeLLM(needs_clarification=False), n_postings=0)

    def always_fails(url, params=None, timeout=None):
        import requests
        raise requests.ConnectionError("boom")

    sa.requests.get = always_fails
    # Speed up the backoff sleeps for the test.
    sa.time.sleep = lambda _: None
    out = sa.search_jobs.invoke({"title": "Data Analyst", "location": "Bangalore"})
    assert out["postings"] == []
    assert out["error"] and "boom" in out["error"]


def test_pay_stats_ignore_hourly_values():
    postings = [
        {"salary_min": 300, "salary_max": 400},      # hourly-looking, excluded
        {"salary_min": 600000, "salary_max": 800000},
        {"salary_min": 700000, "salary_max": 900000},
    ]
    mids = sa._annual_midpoints(postings)
    assert mids == [700000.0, 800000.0]


def test_markdown_renders():
    brief = {
        "role": "Data Analyst", "location": "Bangalore", "summary": "s",
        "insights": [{"text": "x", "confidence": "High", "posting_count": 30}],
        "recommended_title": "Data Analyst", "salary_band": "b", "lead_skills": ["SQL"],
        "hiring_outlook": "Competitive", "outlook_reason": "r", "run_notes": ["n"],
    }
    md = sa.to_markdown(brief)
    assert md.startswith("# Market Brief") and "## Hiring outlook" in md


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {t.__name__}: {exc!r}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
