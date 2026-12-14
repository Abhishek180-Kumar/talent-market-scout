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

## LLM provider

The agent uses **Google Gemini** by default when `GOOGLE_API_KEY` is set. Claude (Anthropic) is
also supported: set `LLM_PROVIDER=anthropic` and `ANTHROPIC_API_KEY`.

Model names change over time. The model is set with `GEMINI_MODEL` (default in code is
`gemini-2.5-flash`, which Google has retired for new users). The live runs in `samples/` used
`gemini-3.5-flash-lite`. Set `GEMINI_MODEL=gemini-3.5-flash-lite` in `.env` if the default fails.

## Setup

Requires Python 3.10 or newer.

First, make sure you are inside the folder that contains `scout_agent.py`. Check with `ls`
(Git Bash) or `dir` (Command Prompt). If you do not see `scout_agent.py`, you are one folder too high
or too low.

**Windows, Git Bash:**

```bash
python -m venv .venv
source .venv/Scripts/activate        # Scripts on Windows, bin on Mac/Linux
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
system Python, which is what causes "Permission denied" errors on Windows.

After activation your prompt should start with `(.venv)`. If it does not, the environment is not active.

### Keys you need (put them in `.env`, never commit it)

| Variable | Where to get it |
|---|---|
| `GOOGLE_API_KEY` | Free key from https://aistudio.google.com (Gemini) |
| `ADZUNA_APP_ID` | https://developer.adzuna.com, Dashboard, API Access Details |
| `ADZUNA_APP_KEY` | Same page, Application Key |

Optional: `ANTHROPIC_API_KEY` (only for Claude), `GEMINI_MODEL`, `ADZUNA_COUNTRY`.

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

For an ambiguous request, the questions appear in the terminal. Type one answer and press Enter.
The answer is recorded under "Run notes" in the brief.

Each run writes `brief.json` and `brief.md` into the `--out` folder.

## Web app (Streamlit)

Run the same agent in a browser:

```bash
streamlit run streamlit_app.py
```

Enter a role and location, answer the clarifying question if one appears, and download `brief.json`
or `brief.md`. Keys come from `.streamlit/secrets.toml` (copy `.streamlit/secrets.toml.example`) or
from your environment variables. Never commit `secrets.toml`.

**Live demo:** LIVE_DEMO_URL_HERE

Streamlit Community Cloud runs the app from this repo. The keys are stored in the app's Secrets there,
not in the code.

## Run in VS Code

1. Open the `talent-market-scout` folder in VS Code (File, then Open Folder).
2. Open the integrated terminal (Ctrl+` or Cmd+`) and create the environment as shown in Setup.
3. Pick the interpreter: Ctrl+Shift+P, then "Python: Select Interpreter", then `.venv`.
4. Go to the Run and Debug panel (Ctrl+Shift+D). Pick a configuration from `.vscode/launch.json`:
   - "Run agent: clear request" for the Data Analyst, Bangalore run
   - "Run agent: ambiguous request" for the Engineer, Texas run
   - "Run offline tests" to check the code without any API keys
5. Press the green play button (F5).

## Testing without API keys

```bash
python tests/test_agent_offline.py       # 9 tests: pause, resume, retries, dedupe, stats, errors
```

The tests replace the LLM and Adzuna with fakes, so they run the real graph logic
without network calls or costs. Passing tests do not prove that the real LLM produces good
skills or that Adzuna returns the postings you expect. Those need a live run, which is what
the `samples/` folder shows.

## Samples

Both runs were done live with Gemini and Adzuna.

| Run | Request | Postings analysed | Notes |
|---|---|---|---|
| `samples/clear_run/` | Data Analyst, Bangalore | 106 | Went straight through, no pause |
| `samples/ambiguous_run/` | Engineer, Texas | 161 | Agent asked 2 questions; answer: "Software engineer; whole state of Texas, full-time" |

Each folder contains `brief.json` and `brief.md`. The questions asked and the answer given
are listed under "Run notes" in `samples/ambiguous_run/brief.md`.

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
These are judgement calls, not statistical tests.

## Known limitations

- **Single-pass tool calling.** `fetch` makes one round of model tool calls. If the model
  skips a title, the retry loop only widens the date window; it does not add new titles.
- **Sparse pay data.** In the Bangalore run only 6 of 106 postings (6%) disclosed a usable
  annual salary, so the salary band is directional, not reliable.
- **Sequential batches.** Batch analysis runs one batch after another. LangGraph's `Send` API
  for parallel batches is not implemented.
- **No second pause.** The user cannot approve or edit the search plan before fetching.
- **One clarification round.** After the user answers, the agent does not re-check whether the
  answer is clear enough. A vague answer goes straight into the plan.
- **Salary heuristics.** Values under 1,000 are treated as hourly or unknown and excluded.
  This is a rough rule and can misclassify low annual salaries in some markets.
- **Skill extraction depends on the posting text.** Adzuna descriptions are truncated to about
  1,500 characters in this code, so some skills may be missed.
- **Adzuna coverage varies by country and city.** Small locations may return very few postings,
  and the brief says so.
- **Model names change.** A retired model name fails with a 404. Change `GEMINI_MODEL` to fix it.
- **No long-term memory.** The LangGraph Store stretch goal is not implemented.
- **Not deployed.** This is a command-line app. There is no web UI.

## Project layout

```
talent-market-scout/
├── scout_agent.py                # the whole agent: state, tool, nodes, graph, CLI
├── requirements.txt
├── .env.example                  # placeholders only
├── .gitignore                    # keeps .env and caches out of git
├── README.md
├── WRITEUP_AND_INTERVIEW_PREP.md
├── tests/
│   ├── test_agent_offline.py     # 9 offline tests, no API keys
│   └── test_streamlit_app.py     # 3 UI tests, no API keys
├── streamlit_app.py              # web UI (Streamlit)
├── .streamlit/
│   └── secrets.toml.example      # placeholders for the Secrets
├── .vscode/
│   └── launch.json               # VS Code run configurations
└── samples/
    ├── clear_run/                # brief.json, brief.md
    └── ambiguous_run/            # brief.json, brief.md (questions asked in run notes)
```
