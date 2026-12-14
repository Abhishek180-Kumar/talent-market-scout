# Part A: One-page write-up (draft)

Edit this in your own words before submitting. You must be able to explain every sentence live.
Replace the bracketed parts with the results from your own sample runs.

## Architecture

The agent is a LangGraph `StateGraph` with a typed `ScoutState` (`TypedDict`). The state holds
the request (role, location, details), clarifying questions and answers, the search plan,
deduplicated postings, analysis results, the final brief and run notes. Each field has one
owner: the intake node sets the request, `clarify` adds answers, `fetch` owns postings,
`analyse` owns stats, and `write_brief` owns the brief.

I used a graph rather than a single prompt because the two decisions in the spec (clarify
or skip, and enough postings or retry) are routing decisions. Putting them in conditional
edges makes them visible and testable, and the run notes can record which path was taken.

Analysis is split on purpose. The LLM extracts skills from each posting in batches of 50. Pay
quartiles, employer counts and recency are computed in plain Python, so the numbers in the
brief do not depend on the model's arithmetic.

## Human-in-the-loop

The `clarify` node calls `interrupt()` with the questions. LangGraph saves the state through
a `MemorySaver` checkpointer and stops. The caller shows the questions and collects an answer,
then calls `graph.invoke(Command(resume=answer), config)` with the same `thread_id`. The node
runs again from the start, `interrupt()` now returns the answer, and the graph continues to
`plan`. The pause happens before any API call that costs money, so an unclear request never
triggers a wasted search.

Because the node restarts on resume, `clarify` has no side effects before the `interrupt()` call.
This was a deliberate choice.

## Failure modes (honest version)

- **Tool calling can under-search.** If the model does not call the tool for every title, the
  result set is smaller than the plan. The retry loop only widens the date window.
- **Skill extraction is noisy.** The model sometimes lists tools that appear in company
  boilerplate rather than the actual requirements. Alias merging only covers the names in my map.
- **Salary heuristics are crude.** Values under 1,000 are excluded as hourly. Some real annual
  salaries in low-pay markets may be dropped, and some hourly values in unusual formats may
  be missed.
- **Confidence thresholds are my judgement.** 30 and 10 are not statistically derived.
- **Descriptions are truncated** to about 1,500 characters, so skills listed later may be missed.
- **Small markets return few postings.** The brief says so, but the hiring outlook can look more
  confident than the data supports.
- **Testing status.** [Write here exactly what you ran and what you did not test, e.g. "I ran two
  live searches for India; the Texas run was not tested with real keys."]

## What's next

- Let the model re-plan when a title returns zero results, and add new title variants instead
  of only widening dates.
- Parallel batch analysis with LangGraph's `Send` API.
- A second pause to approve or edit the search plan before fetching.
- A LangGraph Store for user preferences such as currency and default location across runs.
- Replace the hand-written alias map with a fuzzy matcher and a proper skills taxonomy.
- A small evaluation set: hand-labelled postings to measure skill extraction precision.

---

# Part B: Interview prep

## About the AI interview (Kevin)

The invite is from Kevin, an AI interviewer, for the AI Enablement Engineer role. It is a short
conversational interview of up to 20 minutes, covering your background, how you think through
problems, your interests, and how you approach work. Do it in a quiet place, with good audio
and a charged device. If you have not completed it yet, do it first.

Speak in full sentences. Give one concrete example for each answer. Say what you did, why, and
what you learned.

## Likely questions and how to answer

1. **Tell me about yourself.** 60 seconds: your background, one project you are proud of, and
   why you applied to an AI enablement role.
2. **Why AI enablement?** Connect it to something real: a time you helped others adopt a tool,
   or a problem you could not solve with spreadsheets alone.
3. **Walk me through a project you built.** Use the Talent Market Scout agent. Problem, your
   design, one trade-off, one thing that failed, what you would change.
4. **Why LangGraph instead of a plain loop?** Answer: explicit state, visible routing decisions,
   and a built-in pause and resume for human-in-the-loop, which is what the task needed.
5. **How does the pause work?** `interrupt()` stops the graph and saves state. `Command(resume=...)`
   continues on the same thread id.
6. **How do you know the numbers are right?** Counts, pay and skills are computed in code from
   the postings. The LLM writes prose only and is given those facts.
7. **What would break first at scale?** Sequential batches, the single round of tool calls, and
   the API rate limit. Name them, then say how you would address each.
8. **What did you use AI coding tools for, and what did you write yourself?** Be honest. Explain
   each function. If you cannot explain a part, say so and explain what it does.
9. **Where does the agent fail?** Use the failure modes above. Interviewers value honesty here.
10. **Do you have questions for us?** Ask about how the fellowship's AI work is evaluated, or
    what a good first 30 days looks like.

## Live walkthrough: prepare this

They will give you a role and location on the spot. Be ready to:

1. Run `python scout_agent.py --role "<role>" --location "<location>"` and show the output.
2. Trigger the pause with a vague request and answer the question live.
3. Open `scout_agent.py` and walk through: state, `search_jobs` tool, `clarify` with
   `interrupt()`, `route_after_clarity`, `route_after_fetch`, `analyse`, `write_brief`.
4. Explain one decision you would change if you had more time.

Practise this end to end at least twice before the interview. Time yourself. Aim for under
10 minutes for the code walkthrough.

---

# Part C: Submission checklist (deadline: 3 days from receiving the email, received 11 Dec 2026)

Work to a deadline of about 14 Dec 2026, earlier if you can.

- [ ] Get Adzuna and Anthropic API keys. Keep them in `.env` only.
- [ ] Run the agent. Save the clear run (for example Data Analyst, Bangalore) to `samples/clear_run/`.
- [ ] Run the ambiguous run (for example Engineer, Texas, with `ADZUNA_COUNTRY=us`) and answer
      the questions. Save to `samples/ambiguous_run/` with the questions asked.
- [ ] Check every number in both briefs against the postings. Fix any mismatch.
- [ ] Remove any API key or `.env` file from the folder. Run `git grep -i "api_key\|app_key"` to check.
- [ ] Do NOT commit the Joveo assessment PDF to the repo.
- [ ] Create a public GitHub repo. Commit with clear messages (for example "Add LangGraph graph
      skeleton", "Add Adzuna tool", "Add clarifying pause").
- [ ] Turn Part A into a Google Doc or Markdown file. Set sharing to "Anyone with the link can view".
- [ ] Record a 2 to 3 minute demo (Loom, unlisted YouTube or Drive). Set it to anyone with the link.
- [ ] Fill in the Google Form: name, email, GitHub URL, write-up link, video link, LLM provider
      (Anthropic Claude), jobs API (Adzuna), and the implemented features. Tick only what you
      actually built.
- [ ] Tick the three declarations only if they are true. Check that you can explain every part of the code.
