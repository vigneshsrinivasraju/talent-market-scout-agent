# Talent Market Scout Agent

A LangGraph and LangChain agent that gathers job postings for a hiring request and turns them into an evidence-backed talent market brief.

The graph handles intake, clarification, search planning, Adzuna tool calls, up to two broadening attempts, relevance filtering, deterministic salary normalization, structured skill analysis with batches for more than 200 postings, Python-computed demand and employer volume, structured brief generation with confidence tags and a fallback, and JSON/Markdown rendering.

## Project layout

- `src/agent/` — agent state, schemas, nodes, tools, graph, and configuration
- `samples/` — example market briefs
- `tests/` — focused checks for graph behavior and data edge cases

The Data Analyst Bangalore sample is a live Adzuna-backed run from 14 December 2026. The Engineer Texas sample is an illustrative offline example; it is labeled synthetic throughout.

## Assessment constraints

- Keep API keys in a local `.env` file; commit only placeholder values in `.env.example`.
- Do not add the assessment PDF to this repository.
- Build the market analysis from job postings and explainable logic.

## Setup

Create and activate a virtual environment, then install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Fill in `ADZUNA_APP_ID`, `ADZUNA_APP_KEY`, and `LLM_API_KEY` in `.env`. The default adapter uses Google Gemini through LangChain's Google integration. Set `LLM_PROVIDER=google` and use a Gemini model ID such as `gemini-3.8-flash`; do not put a provider name in `LLM_MODEL`. To use OpenAI instead, set `LLM_PROVIDER=openai` and use a valid OpenAI model ID. Keep the real `.env` private.

## Run

Start the interactive CLI:

```bash
PYTHONPATH=src python -m agent.cli
```

Or give the request directly:

```bash
PYTHONPATH=src python -m agent.cli --request "Data Analyst, Bangalore"
```

Run the Streamlit interface, which presents clarification questions in a form and resumes the same graph thread:

```bash
PYTHONPATH=src streamlit run src/agent/streamlit_app.py
```

Each completed run saves `brief.json` and `brief.md` under a unique folder in `outputs/`.

## Edge-case checks

The checks use fake model responses and mocked HTTP calls, so they do not call the LLM or Adzuna:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

They cover vague requests and answers, small-market broadening, missing salary data, Adzuna timeouts and rate limits, and skill batches over 200 postings.

## Current limitations

- `MemorySaver` keeps paused conversations in process memory; restarting the CLI or Streamlit process loses those checkpoints.
- Adzuna provides short description snippets, so skill extraction can only use the text returned by the search API.
- Exchange-rate retrieval uses daily reference rates; if a rate is unavailable, the affected salary records are excluded and noted.

## Graph

```mermaid
flowchart TD
    A([Start]) --> B[Intake]
    B --> C{Clear enough?}
    C -- No --> D[Clarify]
    D -- interrupt and resume --> C
    C -- Yes --> E[Plan search]
    E --> F[Fetch Adzuna postings]
    F -- Under 30 and fewer than 2 retries --> G[Broaden search]
    G --> F
    F -- Enough postings or retries used --> H[Filter relevance]
    H --> I[Normalize salary]
    I --> J[Extract and rank skills]
    J --> K[Analyze demand]
    K --> L[Write structured brief]
    L --> M([End])
```
