"""
Talent Market Scout Agent (LangGraph + LangChain)

Turns a hiring request into an evidence-backed market brief:
demand & volume, compensation, and skills, built from real Adzuna postings.

Graph:
  intake -> check_clarity --(unclear)--> clarify (interrupt) -> plan
                          --(clear)----------------------------> plan
  plan -> fetch -> (enough postings?) --yes--> analyse -> write_brief -> END
                                      --no, retries left--> broaden -> fetch
                                      --no, retries used up--> analyse (brief notes the shortfall)
"""

import argparse
import json
import os
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, TypedDict

import requests
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
ADZUNA_APP_ID = os.getenv("ADZUNA_APP_ID", "")
ADZUNA_APP_KEY = os.getenv("ADZUNA_APP_KEY", "")
ADZUNA_COUNTRY = os.getenv("ADZUNA_COUNTRY", "in")  # "in" for India, "us" for United States, etc.
LLM_MODEL = os.getenv("LLM_MODEL", "claude-sonnet-4-5")

TARGET_POSTINGS = 15   # enough postings to analyse; below this we broaden the search
MAX_RETRIES = 2        # broaden at most twice, then continue with what we have
BATCH_SIZE = 50        # postings per LLM skill-extraction call
CURRENCY_BY_COUNTRY = {"in": "INR", "us": "USD", "gb": "GBP", "ca": "CAD", "au": "AUD", "de": "EUR"}
CURRENCY = CURRENCY_BY_COUNTRY.get(ADZUNA_COUNTRY, "local currency")
MIN_ANNUAL_SALARY = 1000  # values below this are treated as hourly/unknown and excluded from pay stats

# Small alias map so "Postgres" and "PostgreSQL" count as one skill.
SKILL_ALIASES = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "python3": "Python",
    "python": "Python",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "llm": "LLM",
    "llms": "LLM",
    "langchain": "LangChain",
    "langgraph": "LangGraph",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "aws": "AWS",
    "gcp": "GCP",
    "sql": "SQL",
    "excel": "Excel",
    "tableau": "Tableau",
}

def make_llm():
    """Pick the LLM provider.

    LLM_PROVIDER=anthropic (default) uses Claude.
    LLM_PROVIDER=google uses Gemini (free key from aistudio.google.com).
    If LLM_PROVIDER is not set, Gemini is used when only GOOGLE_API_KEY is present.
    """
    provider = os.getenv("LLM_PROVIDER", "").lower()
    if not provider:
        provider = "google" if os.getenv("GOOGLE_API_KEY") and not os.getenv("ANTHROPIC_API_KEY") else "anthropic"

    if provider == "google":
        # Imported here so the Anthropic-only setup does not need this package.
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            temperature=0,
            max_output_tokens=2000,
        )
    return ChatAnthropic(model=LLM_MODEL, temperature=0, max_tokens=2000)


llm = make_llm()


# ---------------------------------------------------------------------------
# Tool: Adzuna job search (exposed to the model with @tool)
# ---------------------------------------------------------------------------
def _normalize(job: dict) -> dict:
    """Flatten an Adzuna result into the fields the agent uses."""
    return {
        "id": str(job.get("id", "")),
        "title": (job.get("title") or "").strip(),
        "company": (job.get("company") or {}).get("display_name", "Unknown"),
        "location": (job.get("location") or {}).get("display_name", ""),
        "created": (job.get("created") or "")[:10],
        "salary_min": job.get("salary_min"),
        "salary_max": job.get("salary_max"),
        "description": (job.get("description") or "")[:1500],
        "url": job.get("redirect_url", ""),
    }


@tool
def search_jobs(title: str, location: str, max_days_old: int = 30) -> dict:
    """Search real job postings for a job title in a location.

    Returns a dict with 'postings' (list of postings) and 'error' (string or None).
    """
    if not ADZUNA_APP_ID or not ADZUNA_APP_KEY:
        return {"postings": [], "error": "Adzuna credentials are missing from .env"}

    url = f"https://api.adzuna.com/v1/api/jobs/{ADZUNA_COUNTRY}/search/1"
    params = {
        "app_id": ADZUNA_APP_ID,
        "app_key": ADZUNA_APP_KEY,
        "what": title,
        "where": location,
        "max_days_old": max_days_old,
        "results_per_page": 50,
        "content-type": "application/json",
    }

    last_error = None
    for attempt in range(3):  # retry on rate limits and transient network errors
        try:
            resp = requests.get(url, params=params, timeout=15)
            if resp.status_code == 429:
                last_error = "rate limited by Adzuna"
                time.sleep(2 ** attempt)
                continue
            resp.raise_for_status()
            results = resp.json().get("results", [])
            return {"postings": [_normalize(j) for j in results], "error": None}
        except requests.RequestException as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            time.sleep(2 ** attempt)
    return {"postings": [], "error": last_error}


# ---------------------------------------------------------------------------
# Pydantic models: structured LLM output and the final brief
# ---------------------------------------------------------------------------
class ClarityCheck(BaseModel):
    needs_clarification: bool
    questions: list[str] = Field(
        default_factory=list,
        description="At most 3 short, targeted questions. Empty when the request is clear.",
    )


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(description="2 to 4 job title variants to search for")
    location: str
    max_days_old: int = Field(default=30, description="Only consider postings newer than this many days")


class SkillsForBatch(BaseModel):
    skills_per_posting: list[list[str]] = Field(
        description="One list of required skills per posting, in the same order as the input"
    )


class BriefText(BaseModel):
    summary: str = Field(description="2 to 3 sentences on the market for this role and location")
    recommended_title: str
    lead_skills: list[str] = Field(description="3 to 5 skills to lead the job description with")
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    outlook_reason: str = Field(description="One line explaining the outlook")


class Insight(BaseModel):
    text: str
    confidence: Literal["High", "Medium", "Low"]
    posting_count: int


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[Insight]
    recommended_title: str
    salary_band: str
    lead_skills: list[str]
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    outlook_reason: str
    run_notes: list[str]


# ---------------------------------------------------------------------------
# Typed graph state
# ---------------------------------------------------------------------------
class ScoutState(TypedDict, total=False):
    role: str                   # e.g. "Data Analyst"
    location: str               # e.g. "Bangalore"
    details: str                # optional: seniority, remote/on-site, currency
    needs_clarification: bool   # set by check_clarity, read by the router
    questions: list[str]        # clarifying questions shown during the pause
    answers: list[str]          # the user's answers, added on resume
    plan: dict                  # SearchPlan as a dict
    postings: list[dict]        # deduplicated postings across all fetch rounds
    fetch_errors: list[str]     # API errors seen during fetching
    retries: int                # how many times we have broadened the search
    stats: dict                 # deterministic analysis results
    brief: dict                 # final MarketBrief as a dict
    run_notes: list[str]        # questions asked, answers, assumptions, shortfalls


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
CLARITY_PROMPT = """You decide whether a hiring request is clear enough to search job postings.
Ask only about ambiguity that would change the results, for example:
- a generic role with no discipline (e.g. "Engineer" could be software, civil or mechanical)
- a region that could mean a whole state or a single city
Ask at most 3 short questions. If the request is clear, set needs_clarification to false and return no questions.
Do not ask about nice-to-know details."""

PLAN_PROMPT = """You draft a search plan for job postings.
Produce 2 to 4 title variants that employers actually use for this role (include the plain title first).
Use the location the user gave, refined by any clarifying answers. Use max_days_old 30 unless the user asked otherwise."""

SKILL_PROMPT = """Extract the concrete skills, tools and technologies each job posting requires.
Return one list per posting, in order. Use short canonical names (e.g. "PostgreSQL", "Python", "Power BI").
Skip soft skills and generic words like "communication". Do not invent skills that are not in the posting text."""

BRIEF_PROMPT = """You write a market brief for a Customer Success Manager to share with a client.
Use ONLY the numbers in the facts you are given. Do not invent figures.
Be specific and honest about thin evidence. The hiring outlook must be exactly one of:
Favourable (plenty of talent relative to demand), Competitive (many employers chasing the same profile),
or Hard to fill (scarce talent or high demand)."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _posting_key(p: dict) -> str:
    return p.get("id") or f"{p['title']}|{p['company']}|{p['location']}".lower()


def _confidence(n: int) -> str:
    """Confidence thresholds (our choice, justified in the write-up)."""
    if n >= 30:
        return "High"
    if n >= 10:
        return "Medium"
    return "Low"


def _canon_skill(raw: str) -> str:
    cleaned = raw.strip()
    return SKILL_ALIASES.get(cleaned.lower(), cleaned)


def _batches(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def _batch_text(batch: list[dict]) -> str:
    lines = []
    for i, p in enumerate(batch, 1):
        lines.append(f"[{i}] {p['title']} at {p['company']}\n{p['description']}")
    return "\n\n".join(lines)


def _annual_midpoints(postings: list[dict]) -> list[float]:
    mids = []
    for p in postings:
        lo, hi = p.get("salary_min"), p.get("salary_max")
        if lo and hi and lo >= MIN_ANNUAL_SALARY and hi >= MIN_ANNUAL_SALARY:
            mids.append((lo + hi) / 2)
    return mids


def _median_age_days(postings: list[dict]) -> int | None:
    ages = []
    now = datetime.now(timezone.utc)
    for p in postings:
        if p.get("created"):
            try:
                created = datetime.fromisoformat(p["created"]).replace(tzinfo=timezone.utc)
                ages.append((now - created).days)
            except ValueError:
                continue
    return int(statistics.median(ages)) if ages else None


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------
def intake(state: ScoutState) -> dict:
    return {
        "role": state["role"].strip(),
        "location": state["location"].strip(),
        "details": state.get("details", "").strip(),
        "answers": [],
        "postings": [],
        "fetch_errors": [],
        "retries": 0,
        "run_notes": [],
    }


def check_clarity(state: ScoutState) -> dict:
    msg = (
        f"Role: {state['role']}\n"
        f"Location: {state['location']}\n"
        f"Details: {state.get('details') or 'none'}"
    )
    decision = llm.with_structured_output(ClarityCheck).invoke(
        [SystemMessage(content=CLARITY_PROMPT), HumanMessage(content=msg)]
    )
    questions = decision.questions[:3]
    return {
        "needs_clarification": decision.needs_clarification and bool(questions),
        "questions": questions,
    }


def clarify(state: ScoutState) -> dict:
    """Human-in-the-loop pause. Execution stops here until Command(resume=...) arrives."""
    answer = interrupt({
        "questions": state["questions"],
        "message": "I need a bit more detail before searching for postings.",
    })
    answer = str(answer).strip()
    return {
        "answers": state.get("answers", []) + [answer],
        "run_notes": state.get("run_notes", []) + [
            f"Clarifying questions asked: {' | '.join(state['questions'])}",
            f"User answer: {answer}",
        ],
    }


def plan(state: ScoutState) -> dict:
    answers = "\n".join(state.get("answers", [])) or "none"
    msg = (
        f"Role: {state['role']}\n"
        f"Location: {state['location']}\n"
        f"Details: {state.get('details') or 'none'}\n"
        f"Clarifying answers: {answers}"
    )
    search_plan = llm.with_structured_output(SearchPlan).invoke(
        [SystemMessage(content=PLAN_PROMPT), HumanMessage(content=msg)]
    )
    return {"plan": search_plan.model_dump()}


def fetch(state: ScoutState) -> dict:
    """Tool calling: the model decides which search_jobs calls to make from the plan."""
    search_plan = state["plan"]
    llm_with_tools = llm.bind_tools([search_jobs])
    instruction = (
        f"Search for job postings in '{search_plan['location']}' for each of these titles: "
        f"{', '.join(search_plan['title_variants'])}. Call search_jobs once per title."
    )
    ai_message = llm_with_tools.invoke([
        SystemMessage(content="You are a recruiting research assistant. Use the search_jobs tool."),
        HumanMessage(content=instruction),
    ])

    fresh, errors = [], []
    for call in ai_message.tool_calls:
        args = {**call["args"], "max_days_old": search_plan["max_days_old"]}
        result = search_jobs.invoke(args)
        if result["error"]:
            errors.append(result["error"])
        fresh.extend(result["postings"])

    # Merge with postings from earlier rounds and deduplicate.
    seen = {_posting_key(p) for p in state.get("postings", [])}
    merged = list(state.get("postings", []))
    for p in fresh:
        key = _posting_key(p)
        if key not in seen:
            seen.add(key)
            merged.append(p)

    notes = state.get("run_notes", [])
    notes = notes + [f"Fetch round: {len(fresh)} postings returned, {len(merged)} unique so far."]
    return {
        "postings": merged,
        "fetch_errors": state.get("fetch_errors", []) + errors,
        "run_notes": notes,
    }


def broaden(state: ScoutState) -> dict:
    search_plan = dict(state["plan"])
    search_plan["max_days_old"] = min(search_plan["max_days_old"] * 3, 180)
    retries = state.get("retries", 0) + 1
    return {
        "plan": search_plan,
        "retries": retries,
        "run_notes": state.get("run_notes", []) + [
            f"Too few postings; broadened to the last {search_plan['max_days_old']} days (retry {retries})."
        ],
    }


def analyse(state: ScoutState) -> dict:
    postings = state.get("postings", [])
    notes = list(state.get("run_notes", []))

    if not postings:
        notes.append("No postings were found, so no market statistics could be computed.")
        return {"stats": {"count": 0}, "run_notes": notes}

    # Skills: LLM extraction in batches, then merge counts with alias normalisation.
    skill_counts: Counter = Counter()
    for batch in _batches(postings, BATCH_SIZE):
        extracted = llm.with_structured_output(SkillsForBatch).invoke([
            SystemMessage(content=SKILL_PROMPT),
            HumanMessage(content=_batch_text(batch)),
        ])
        per_posting = extracted.skills_per_posting[:len(batch)]
        per_posting += [[]] * (len(batch) - len(per_posting))  # pad if the model returned fewer lists
        for skills in per_posting:
            skill_counts.update({_canon_skill(s) for s in skills if s.strip()})

    # Pay: deterministic, so every number traces back to postings.
    mids = _annual_midpoints(postings)
    pay_stats = {}
    if len(mids) >= 2:
        q1, median, q3 = statistics.quantiles(mids, n=4)
        pay_stats = {"q1": q1, "median": median, "q3": q3}

    total = len(postings)
    stats = {
        "count": total,
        "disclosed_pay_count": len(mids),
        "disclosed_pay_share": round(len(mids) / total, 2),
        "pay": pay_stats,
        "top_skills": skill_counts.most_common(8),
        "top_employers": Counter(p["company"] for p in postings).most_common(5),
        "median_age_days": _median_age_days(postings),
    }
    notes.append(f"Analysed {total} postings in {-(-total // BATCH_SIZE)} batch(es).")
    return {"stats": stats, "run_notes": notes}


def write_brief(state: ScoutState) -> dict:
    stats = state["stats"]
    notes = list(state.get("run_notes", []))

    if stats.get("count", 0) == 0:
        brief = MarketBrief(
            role=state["role"], location=state["location"],
            summary="No relevant postings were found, so this brief cannot describe the market.",
            insights=[], recommended_title=state["role"], salary_band="Not enough data",
            lead_skills=[], hiring_outlook="Hard to fill",
            outlook_reason="No postings found; treat as directional only.",
            run_notes=notes,
        )
        return {"brief": brief.model_dump()}

    facts = json.dumps(stats, default=str)
    text = llm.with_structured_output(BriefText).invoke([
        SystemMessage(content=BRIEF_PROMPT),
        HumanMessage(content=f"Role: {state['role']}\nLocation: {state['location']}\nFacts:\n{facts}"),
    ])

    insights = _build_insights(stats)
    pay = stats.get("pay") or {}
    if pay:
        salary_band = (
            f"{CURRENCY} {pay['q1']:,.0f} to {CURRENCY} {pay['q3']:,.0f} per year "
            f"(median {CURRENCY} {pay['median']:,.0f}; middle 50%), "
            f"based on {stats['disclosed_pay_count']} postings"
        )
    else:
        salary_band = "Not enough postings with pay disclosed to set a band"

    notes += [
        f"Postings analysed: {stats['count']}.",
        "Assumption: salaries are annual and in the local currency of the Adzuna country; "
        "values below 1,000 are treated as hourly or unknown and excluded.",
        "Assumption: skills are counted once per posting after alias merging.",
    ]
    if state.get("retries", 0) >= 2 and stats["count"] < TARGET_POSTINGS:
        notes.append("Search was broadened twice and still returned few postings; brief is directional.")
    if state.get("fetch_errors"):
        notes.append(f"API issues during fetch: {len(state['fetch_errors'])} (see logs).")

    brief = MarketBrief(
        role=state["role"],
        location=state["location"],
        summary=text.summary,
        insights=insights,
        recommended_title=text.recommended_title,
        salary_band=salary_band,
        lead_skills=text.lead_skills,
        hiring_outlook=text.hiring_outlook,
        outlook_reason=text.outlook_reason,
        run_notes=notes,
    )
    return {"brief": brief.model_dump()}


def _build_insights(stats: dict) -> list[Insight]:
    insights = [Insight(
        text=f"{stats['count']} relevant postings found; median posting age is "
             f"{stats['median_age_days'] if stats['median_age_days'] is not None else 'unknown'} days.",
        confidence=_confidence(stats["count"]),
        posting_count=stats["count"],
    )]
    top_employers = stats.get("top_employers", [])
    if top_employers:
        names = ", ".join(f"{name} ({n})" for name, n in top_employers[:3])
        insights.append(Insight(
            text=f"Most active employers: {names}.",
            confidence=_confidence(stats["count"]),
            posting_count=stats["count"],
        ))
    disclosed = stats["disclosed_pay_count"]
    insights.append(Insight(
        text=f"{stats['disclosed_pay_share']:.0%} of postings disclose a usable annual salary.",
        confidence=_confidence(disclosed),
        posting_count=disclosed,
    ))
    for skill, n in stats.get("top_skills", [])[:3]:
        insights.append(Insight(
            text=f"{skill} is requested in {n} of {stats['count']} postings ({n / stats['count']:.0%}).",
            confidence=_confidence(n),
            posting_count=n,
        ))
    return insights


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------
def route_after_clarity(state: ScoutState) -> Literal["clarify", "plan"]:
    return "clarify" if state.get("needs_clarification") else "plan"


def route_after_fetch(state: ScoutState) -> Literal["broaden", "analyse"]:
    if len(state.get("postings", [])) >= TARGET_POSTINGS:
        return "analyse"
    if state.get("retries", 0) < MAX_RETRIES:
        return "broaden"
    return "analyse"


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------
def build_graph():
    g = StateGraph(ScoutState)
    g.add_node("intake", intake)
    g.add_node("check_clarity", check_clarity)
    g.add_node("clarify", clarify)
    g.add_node("plan", plan)
    g.add_node("fetch", fetch)
    g.add_node("broaden", broaden)
    g.add_node("analyse", analyse)
    g.add_node("write_brief", write_brief)

    g.add_edge(START, "intake")
    g.add_edge("intake", "check_clarity")
    g.add_conditional_edges("check_clarity", route_after_clarity, {"clarify": "clarify", "plan": "plan"})
    g.add_edge("clarify", "plan")
    g.add_edge("plan", "fetch")
    g.add_conditional_edges("fetch", route_after_fetch, {"broaden": "broaden", "analyse": "analyse"})
    g.add_edge("broaden", "fetch")
    g.add_edge("analyse", "write_brief")
    g.add_edge("write_brief", END)

    return g.compile(checkpointer=MemorySaver())


graph = build_graph()


# ---------------------------------------------------------------------------
# Running the agent, including the pause and resume loop
# ---------------------------------------------------------------------------
def run(role: str, location: str, details: str = "", thread_id: str = "run-1", ask=input) -> dict:
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke({"role": role, "location": location, "details": details}, config)

    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        print("\nThe agent needs a bit more detail:")
        for i, question in enumerate(payload["questions"], 1):
            print(f"  {i}. {question}")
        answer = ask("Your answer: ")
        result = graph.invoke(Command(resume=answer), config)  # resume the same paused thread

    return result["brief"]


def to_markdown(brief: dict) -> str:
    lines = [
        f"# Market Brief: {brief['role']} in {brief['location']}",
        "",
        "## Summary",
        brief["summary"],
        "",
        "## Insights",
    ]
    for ins in brief["insights"]:
        lines.append(f"- {ins['text']} *(Confidence: {ins['confidence']}, {ins['posting_count']} postings)*")
    lines += [
        "",
        "## Recommendations",
        f"- **Suggested job title:** {brief['recommended_title']}",
        f"- **Salary band:** {brief['salary_band']}",
        f"- **Lead the job description with:** {', '.join(brief['lead_skills']) or 'not enough data'}",
        "",
        "## Hiring outlook",
        f"**{brief['hiring_outlook']}.** {brief['outlook_reason']}",
        "",
        "## Run notes",
    ]
    lines += [f"- {note}" for note in brief["run_notes"]]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent")
    parser.add_argument("--role", required=True, help='e.g. "Data Analyst"')
    parser.add_argument("--location", required=True, help='e.g. "Bangalore"')
    parser.add_argument("--details", default="", help="optional: seniority, remote/on-site, currency")
    parser.add_argument("--out", default="samples/run", help="folder for brief.json and brief.md")
    args = parser.parse_args()

    brief = run(args.role, args.location, args.details)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "brief.json").write_text(json.dumps(brief, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "brief.md").write_text(to_markdown(brief), encoding="utf-8")
    print(f"\nBrief written to {out}/brief.json and {out}/brief.md")
