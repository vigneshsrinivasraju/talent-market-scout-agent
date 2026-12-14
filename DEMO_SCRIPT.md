# 2–3 minute demo walkthrough

Record the screen while walking through the code and one report. Keep `.env` and all key values off screen.

## 0:00–0:25 — Problem and output

“This Talent Market Scout takes a role and location, checks whether it needs clarification, searches job postings, and produces an evidence-backed brief. Here is the live Data Analyst Bangalore run: it analyzed 55 relevant postings after removing 7 irrelevant results.”

Show `samples/data_analyst_bangalore/brief.md` and note that the run is dated 14 December 2026.

## 0:25–0:55 — Graph and state

Show `src/agent/state.py` and `src/agent/graph.py`.

“The typed state makes the request, answers, search plan, postings, retry count, computed analysis, and final brief explicit. The graph has two routing decisions: whether to clarify and whether to broaden a sparse search.”

## 0:55–1:25 — Human pause

Show `make_clarity_node`, `make_clarify_node`, and `route_after_clarity` in `src/agent/nodes.py`.

“When role or location is ambiguous, the clarify node calls `interrupt()`. The CLI or Streamlit UI collects answers and resumes the same checkpoint with `Command(resume=...)`. A single follow-up round is allowed; remaining ambiguity becomes a written assumption.”

If you show the Engineer Texas sample, say explicitly that its statistics are synthetic and its clarification exchange is illustrative.

## 1:25–1:55 — Job search and retry

Show `src/agent/tools.py` and the fetch/broaden nodes in `src/agent/nodes.py`.

“The Adzuna search is a LangChain tool bound to the model. Results are normalized and deduplicated; timeouts and rate limits return safe errors. If fewer than 30 relevant postings are found, the graph can broaden the search twice.”

## 1:55–2:25 — Explainable analysis

Show `src/agent/salary.py`, `src/agent/skills.py`, `src/agent/demand.py`, and the brief-writing node.

“Python computes salary ranges, recency, employer counts, skill counts, and confidence thresholds. The model extracts skills and writes a Pydantic brief from aggregate statistics, so the final summary does not receive raw postings.”

## 2:25–2:50 — Limitations and close

Show `WRITEUP.md` and the sample notes.

“The Bangalore sample is live, while Engineer Texas remains a synthetic clarification example. Salary disclosure is sparse, Adzuna descriptions are short, and MemorySaver only persists during a running process. With more time I’d replace the synthetic sample with a live ambiguous run and add durable checkpoints.”
