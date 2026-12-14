"""Shared, typed data passed between the graph's nodes."""

from typing import Any, TypedDict


class TalentMarketState(TypedDict, total=False):
    """Optional keys let each node add information as the request is processed."""

    raw_request: str  # Original hiring request, retained so later nodes can refer back to it.
    role: str | None  # Normalized role title used to search and describe the market.
    location: str | None  # Requested location used to scope the job search.
    seniority: str | None  # Optional experience level that can refine the search.
    remote_pref: str | None  # Remote, hybrid, or on-site preference when the user gives one.
    currency: str | None  # Currency for salary results, defaulting to INR when unspecified.
    needs_clarification: bool  # Whether the request needs answers before planning the search.
    clarifying_questions: list[str]  # Questions shown to the user when important details are unclear.
    user_answers: dict[str, str]  # Answers keyed by question so the clarification history is traceable.
    clarification_round: int  # Completed interrupt rounds, limiting follow-up questions to one round.
    search_plan: dict[str, Any] | None  # Structured search choices shared by fetch and retry nodes.
    postings: list[dict[str, Any]]  # Normalized job records collected from the jobs API.
    retry_count: int  # Number of broadening attempts already used, capped by the graph logic.
    analysis_results: dict[str, Any] | None  # Computed pay, demand, and skills evidence for the brief.
    brief: dict[str, Any] | None  # Final structured market brief ready for JSON and Markdown rendering.
    run_notes: list[str]  # Assumptions, data limitations, and user-visible decisions made during this run.
