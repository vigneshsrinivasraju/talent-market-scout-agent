# Talent Market Scout Agent — Architecture Write-up

## Architecture

The agent uses a typed LangGraph `StateGraph`. Intake and clarity nodes parse the hiring request and decide whether a useful search can be made. A search planner creates title variants; the Adzuna `@tool`, bound to the model, fetches and deduplicates listings. A conditional route allows up to two broader searches when fewer than 30 postings are found. The graph then filters relevance, computes salary and demand metrics in Python, extracts skills with Pydantic structured output, and writes a Pydantic `MarketBrief` from aggregate statistics. The JSON and Markdown renderers save the final result and its audit context.

Salary arithmetic, recency, employer counts, skill normalization, and confidence thresholds are deterministic Python. The brief writer receives only role context and computed aggregates, never raw job records. If structured generation fails twice, the graph creates a deterministic fallback brief.

## Human in the loop

When role or location wording is materially ambiguous, the clarity route enters a node that calls LangGraph `interrupt()`. The CLI or Streamlit UI displays the questions, collects answers, and resumes the same `thread_id` with `Command(resume=...)`. One follow-up round is allowed. If the request remains vague, the graph proceeds with the original wording and records that assumption in the run notes. `MemorySaver` makes this work within a running process.

## Honest failure modes

- Adzuna timeouts and rate limits return safe error objects. HTTP 429 responses receive three exponential-backoff retries. When the search remains sparse, the graph broadens it twice and records the final count.
- Adzuna supplies short description snippets, not full job descriptions. Skills may therefore be missing when a snippet omits them.
- Salary disclosure is incomplete. Unknown currencies, unavailable conversion rates, invalid ranges, and outliers are excluded and noted; the brief reports the usable salary sample.
- An LLM can omit a structured result or fail. Missing skill rows are counted as no extracted skills. Brief generation retries once, then uses computed statistics for its fallback.
- The Data Analyst Bangalore sample is a live Adzuna-backed run from 14 December 2026. The Engineer Texas sample remains a clearly labeled synthetic offline example; it demonstrates the clarification flow but is not evidence about current postings.
- `MemorySaver` is in process only. Restarting the app loses pending clarification checkpoints.

## What is next

With the exposed keys rotated and configured, run Engineer Texas through the clarification flow and replace its illustrative snapshot with a dated live result. For a deployed version, use durable checkpoint storage, consider LangGraph `Send` for parallel skill batches, and add provider-specific monitoring and usage controls.
