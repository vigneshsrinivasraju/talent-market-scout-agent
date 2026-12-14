"""Compile intake, job collection, relevance filtering, and market analysis."""

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from .nodes import (
    make_clarify_node,
    make_clarity_node,
    make_broaden_search_node,
    make_demand_analysis_node,
    make_fetch_postings_node,
    make_intake_node,
    make_plan_search_node,
    make_relevance_filter_node,
    make_salary_analysis_node,
    make_skills_analysis_node,
    make_write_brief_node,
    route_after_clarity,
    route_after_fetch,
)
from .state import TalentMarketState


def build_graph(model: BaseChatModel) -> Any:
    """Build the graph through collection, computed analysis, and structured brief writing."""
    builder = StateGraph(TalentMarketState)
    builder.add_node("intake", make_intake_node(model))
    builder.add_node("check_clarity", make_clarity_node(model))
    builder.add_node("clarify", make_clarify_node(model))
    builder.add_node("plan_search", make_plan_search_node(model))
    builder.add_node("fetch_postings", make_fetch_postings_node(model))
    builder.add_node("broaden_search", make_broaden_search_node(model))
    builder.add_node("filter_relevance", make_relevance_filter_node(model))
    builder.add_node("analyze_salary", make_salary_analysis_node())
    builder.add_node("analyze_skills", make_skills_analysis_node(model))
    builder.add_node("analyze_demand", make_demand_analysis_node())
    builder.add_node("write_brief", make_write_brief_node(model))

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "check_clarity")
    builder.add_conditional_edges(
        "check_clarity",
        route_after_clarity,
        {
            "clarify": "clarify",
            "plan_search": "plan_search",
        },
    )
    builder.add_edge("clarify", "check_clarity")
    builder.add_edge("plan_search", "fetch_postings")
    builder.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
        {
            "broaden_search": "broaden_search",
            "continue": "filter_relevance",
        },
    )
    builder.add_edge("broaden_search", "fetch_postings")
    builder.add_edge("filter_relevance", "analyze_salary")
    builder.add_edge("analyze_salary", "analyze_skills")
    builder.add_edge("analyze_skills", "analyze_demand")
    builder.add_edge("analyze_demand", "write_brief")
    # Step 18 adds the JSON and Markdown renderers after the structured brief is ready.
    builder.add_edge("write_brief", END)

    # MemorySaver retains paused state while this process stays alive.
    return builder.compile(checkpointer=MemorySaver())


def thread_config(thread_id: str) -> dict[str, dict[str, str]]:
    """Return the config needed to start or resume one graph conversation."""
    if not thread_id.strip():
        raise ValueError("thread_id must be a non-empty string.")
    return {"configurable": {"thread_id": thread_id}}


def start_graph(app: Any, raw_request: str, thread_id: str) -> Any:
    """Start a run with an ID that can be reused if clarification pauses it."""
    initial_state: TalentMarketState = {
        "raw_request": raw_request,
        "clarifying_questions": [],
        "user_answers": {},
        "clarification_round": 0,
        "run_notes": [],
    }
    return app.invoke(initial_state, config=thread_config(thread_id))


def resume_graph(app: Any, thread_id: str, answers: dict[str, str]) -> Any:
    """Resume the paused clarify node on the same thread with the user's answers."""
    return app.invoke(
        Command(resume=answers),
        config=thread_config(thread_id),
    )
