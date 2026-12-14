# Talent Market Scout Agent

A LangGraph agent that turns a hiring request (role + location) into an evidence-backed
market brief: how many relevant postings exist, what they pay, which skills employers want,
and how hard the role will be to hire.

It asks the user clarifying questions when the request is ambiguous, pauses until they answer,
resumes on the same thread, fetches real postings from the Adzuna API through a tool the LLM
decides to call, and outputs the brief as JSON and Markdown.

## How it works

```
intake -> check_clarity --(unclear)--> clarify (interrupt) -> plan
                        --(clear)------------------------> plan
plan -> fetch -> enough postings? --yes--> analyse -> write_brief -> END
                                  --no (retries left)--> broaden -> fetch
                                  --no (retries used up)--> analyse
```

| Piece | What it does |
|---|---|
| `ScoutState` | Typed `TypedDict` holding role, location, answers, plan, postings, stats, brief, run notes |
| `check_clarity` | LLM decides if the request needs clarification (structured output: `ClarityCheck`) |
| `clarify` | Calls `interrupt()` to pause and show 1 to 3 questions; resumes with `Command(resume=answer)` |
| `plan` | LLM drafts title variants and a date window (structured output: `SearchPlan`) |
| `fetch` | LLM bound to the `search_jobs` `@tool` makes the tool calls; results are deduplicated |
| `broaden` | Widens the date window (30 to 90 to 180 days), at most 2 retries |
| `analyse` | LLM extracts skills in batches of 50; pay and employer stats are computed in code |
| `write_brief` | Assembles a `MarketBrief` Pydantic model; LLM writes only the prose and outlook |
| `MemorySaver` | Checkpointer so a paused run resumes on the same `thread_id` |

## Setup

Requires Python 3.10 or newer.

First, make sure you are inside the folder that contains `scout_agent.py`. Check with `ls`
(Git Bash) or `dir` (Command Prompt). If you do not see `scout_agent.py`, you are one folder too high
or too low.

**Windows, Git Bash** (the terminal you are using):

```bash
python -m venv .venv
source .venv/Scripts/activate        # note: Scripts on Windows, bin on Mac/Linux
python -m pip install -r requirements.txt
cp .env.example .env                 # then open .env and fill in your keys
```

**Windows, Command Prompt or PowerShell:**

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
copy .env.example .env
```

**Mac or Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Always use `python -m pip` inside the activated `.venv`, not a bare `pip`. A bare `pip` can point to the
system Python, which is what caused the "Permission denied" error on Windows.

After activation your prompt should start with `(.venv)`. If it does not, the environment is not active.

Get a free Adzuna key at https://developer.adzuna.com/ and an Anthropic key at
https://console.anthropic.com/. Keep both in `.env`. Never commit `.env`.

## Running

Clear request (goes straight through, no pause):

```bash
python scout_agent.py --role "Data Analyst" --location "Bangalore" --out samples/clear_run
```

Ambiguous request (pauses to ask questions):

```bash
ADZUNA_COUNTRY=us python scout_agent.py --role "Engineer" --location "Texas" --out samples/ambiguous_run
```

Note: `ADZUNA_COUNTRY` must match the location. Bangalore needs `in`. Texas needs `us`.

Optional details can be passed with `--details "Senior, remote, INR"`.

Each run writes `brief.json` and `brief.md` into the `--out` folder. The questions asked and
answers given are listed under "Run notes" in the brief.

## Run in VS Code

1. Open the `talent-market-scout` folder in VS Code (File, then Open Folder).
2. Open the integrated terminal (Ctrl+` or Cmd+`) and create the environment as shown in Setup.
3. Pick the interpreter: Ctrl+Shift+P, then "Python: Select Interpreter", then `.venv`.
4. Go to the Run and Debug panel (Ctrl+Shift+D). Pick a configuration from `.vscode/launch.json`:
   - "Run agent: clear request" for the Data Analyst, Bangalore run
   - "Run agent: ambiguous request" for the Engineer, Texas run
   - "Run offline tests" to check the code without any API keys
5. Press the green play button (F5).

For an ambiguous run, the questions appear in the terminal. Type your answer and press Enter.

## Testing without API keys

```bash
python tests/test_agent_offline.py       # 9 tests: pause, resume, retries, dedupe, stats, errors
python tests/make_offline_demo.py        # writes samples/offline_demo_FAKE_DATA (fake data, format only)
```

The tests replace the LLM and Adzuna with fakes, so they run the real graph logic
without any network calls or costs. Passing tests do not prove that the real LLM
produces good skills or that Adzuna returns the postings you expect. Those need a live run.

## Samples

The `samples/` folder holds two runs: one clear request and one ambiguous request that triggers
the clarifying pause. Each contains `brief.json`, `brief.md`, and the questions asked (if any).

## Design decisions

- **Pause and resume with `interrupt()`.** The node that asks questions calls `interrupt()`,
  so nothing after it runs until the user answers. A `MemorySaver` checkpointer keeps the state
  on the thread, so `Command(resume=...)` continues from the same point.
- **Two routing decisions live in the graph.** `route_after_clarity` decides whether to pause.
  `route_after_fetch` decides whether to broaden the search. Both are conditional edges, not
  logic hidden inside a node.
- **The model decides how to use the tool.** `fetch` binds `search_jobs` to the LLM, which
  chooses the title queries. The agent code executes the calls and deduplicates the results.
- **Numbers come from code, prose comes from the LLM.** Counts, pay quartiles, employer
  rankings and skill counts are computed deterministically. The LLM writes the summary and
  recommendations from those facts, and the brief's numbers always trace back to postings.
- **Structured output everywhere.** Every LLM output is a Pydantic model, so malformed output
  fails loudly instead of being parsed from free text.

## Confidence thresholds

On every insight: High if 30 or more postings support it, Medium if 10 to 29, Low if fewer.
These are judgement calls, not statistical tests. The write-up explains why.

## Known limitations

- **Single-pass tool calling.** `fetch` makes one round of model tool calls. If the model
  skips a title, the retry loop only widens the date window; it does not add new titles.
- **Sequential batches.** Batch analysis runs one batch after another. LangGraph's `Send` API
  for parallel batches is not implemented.
- **No second pause.** The user cannot approve or edit the search plan before fetching.
- **One clarification round.** After the user answers, the agent does not re-check whether the
  answer is clear enough. A vague answer goes straight into the plan.
- **Salary heuristics.** Values under 1,000 are treated as hourly or unknown and excluded.
  This is a rough rule and can misclassify low annual salaries in some markets.
- **Skill extraction depends on the posting text.** Adzuna descriptions are often truncated
  to around 1,500 characters in this code, so some skills may be missed.
- **Adzuna coverage varies by country and city.** Small locations may return very few postings,
  and the brief will say so.
- **No long-term memory.** The LangGraph Store stretch goal is not implemented.
- **Not deployed.** This is a command-line app. There is no web UI.

## Project layout

```
talent-market-scout/
├── scout_agent.py        # the whole agent: state, tool, nodes, graph, CLI
├── requirements.txt
├── .env.example          # placeholders only
├── README.md
└── samples/
    ├── clear_run/        # brief.json, brief.md
    └── ambiguous_run/    # brief.json, brief.md, questions asked in run notes
```
