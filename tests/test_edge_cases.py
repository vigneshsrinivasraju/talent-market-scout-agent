"""Focused offline checks for the assessment's requested edge cases."""

import json
import os
import unittest
from collections import deque
from unittest.mock import patch

import requests
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from agent.graph import resume_graph, thread_config
from agent.models import (
    BatchAnalysis,
    ClarityCheck,
    IntakeDetails,
    PostingSkillExtraction,
    SearchPlan,
)
from agent.nodes import (
    make_broaden_search_node,
    make_clarify_node,
    make_clarity_node,
    make_skills_analysis_node,
    route_after_clarity,
    route_after_fetch,
)
from agent.salary import analyze_salaries
from agent.state import TalentMarketState
from agent import tools as adzuna_tools
from agent import config as agent_config
from agent.config import Settings
from agent.llm import create_chat_model


class _FakeStructuredModel:
    """Small stand-in for a LangChain model's structured-output wrapper."""

    def __init__(self, model, schema):
        self.model = model
        self.schema = schema

    def invoke(self, messages):
        return self.model.respond(self.schema, messages)


class _FakeModel:
    """Return queued schemas or delegate each call to a test-specific handler."""

    def __init__(self, responses=None, handler=None):
        self.responses = {
            schema: deque(items) for schema, items in (responses or {}).items()
        }
        self.handler = handler
        self.batch_sizes = []

    def with_structured_output(self, schema):
        return _FakeStructuredModel(self, schema)

    def respond(self, schema, messages):
        if self.handler is not None:
            return self.handler(schema, messages)
        return self.responses[schema].popleft()


def _clarification_app(model):
    """Build a small real interrupt graph around the production clarification nodes."""
    builder = StateGraph(TalentMarketState)
    builder.add_node("check_clarity", make_clarity_node(model))
    builder.add_node("clarify", make_clarify_node(model))
    builder.add_edge(START, "check_clarity")
    builder.add_conditional_edges(
        "check_clarity",
        route_after_clarity,
        {"clarify": "clarify", "plan_search": END},
    )
    builder.add_edge("clarify", "check_clarity")
    return builder.compile(checkpointer=MemorySaver())


def _vague_state():
    return {
        "raw_request": "Engineer, Texas",
        "role": "Engineer",
        "location": "Texas",
        "clarifying_questions": [],
        "user_answers": {},
        "clarification_round": 0,
        "run_notes": [],
    }


def _interrupt_questions(result):
    return list(result["__interrupt__"][0].value["questions"])


class AgentEdgeCaseTests(unittest.TestCase):
    def test_config_rejects_nonempty_placeholder_credentials(self):
        template_values = {
            "ADZUNA_APP_ID": "your_adzuna_app_id",
            "ADZUNA_APP_KEY": "your_adzuna_app_key",
            "LLM_API_KEY": "your_google_ai_studio_api_key",
            "LLM_MODEL": "gemini-3.8-flash",
        }
        with (
            patch.object(agent_config, "load_dotenv"),
            patch.dict(os.environ, template_values, clear=True),
        ):
            with self.assertRaisesRegex(RuntimeError, "Placeholder value"):
                agent_config.load_settings()

    def test_config_explains_that_model_must_be_a_model_id(self):
        settings = {
            "ADZUNA_APP_ID": "example-id",
            "ADZUNA_APP_KEY": "example-key",
            "LLM_API_KEY": "example-llm-key",
            "LLM_MODEL": "Google AI Studio",
            "LLM_PROVIDER": "google",
        }
        with (
            patch.object(agent_config, "load_dotenv"),
            patch.dict(os.environ, settings, clear=True),
        ):
            with self.assertRaisesRegex(RuntimeError, "model ID"):
                agent_config.load_settings()

    def test_google_chat_model_supports_structured_output_and_bound_tools(self):
        model = create_chat_model(
            Settings(
                "example-id",
                "example-adzuna-key",
                "example-llm-key",
                "gemini-3.8-flash",
                "google",
            )
        )

        structured = model.with_structured_output(IntakeDetails)
        tool_bound = model.bind_tools([adzuna_tools.search_adzuna_jobs])

        self.assertIsNotNone(structured)
        self.assertIsNotNone(tool_bound)

    def test_vague_request_pauses_with_targeted_question(self):
        model = _FakeModel(
            {ClarityCheck: [ClarityCheck(is_clear=False, questions=["Which type of engineer?"])]}
        )
        app = _clarification_app(model)
        result = app.invoke(_vague_state(), config=thread_config("vague-request"))

        self.assertIn("__interrupt__", result)
        self.assertEqual(_interrupt_questions(result), ["Which type of engineer?"])

    def test_vague_answer_gets_one_follow_up_then_records_assumption(self):
        model = _FakeModel(
            {
                ClarityCheck: [
                    ClarityCheck(is_clear=False, questions=["Which type of engineer?"]),
                    ClarityCheck(is_clear=False, questions=["What engineering specialty?"]),
                    ClarityCheck(is_clear=False, questions=["Please be more specific."]),
                ],
                IntakeDetails: [
                    IntakeDetails(role="Engineer", location="Texas"),
                    IntakeDetails(role="Engineer", location="Texas"),
                ],
            }
        )
        app = _clarification_app(model)
        thread_id = "vague-answer"
        result = app.invoke(_vague_state(), config=thread_config(thread_id))
        first_question = _interrupt_questions(result)[0]

        result = resume_graph(app, thread_id, {first_question: "Engineer"})
        second_question = _interrupt_questions(result)[0]
        self.assertNotEqual(first_question, second_question)

        result = resume_graph(app, thread_id, {second_question: "Still an engineer"})
        self.assertNotIn("__interrupt__", result)
        self.assertFalse(result["needs_clarification"])
        self.assertEqual(result["clarification_round"], 2)
        self.assertTrue(any("proceeding with role 'Engineer'" in note for note in result["run_notes"]))

    def test_niche_small_town_search_broadens_nearby_area_and_dates(self):
        broader_plan = SearchPlan(
            title_variants=["Veterinary Oncologist", "Veterinary Specialist"],
            location="Minneapolis",
            country_code="us",
            max_days_old=30,
            target_postings=50,
        )
        model = _FakeModel({SearchPlan: [broader_plan]})
        node = make_broaden_search_node(model)
        state = {
            "raw_request": "Veterinary Oncologist, Bemidji",
            "role": "Veterinary Oncologist",
            "location": "Bemidji",
            "seniority": "senior",
            "retry_count": 0,
            "postings": [{"id": "one"}],
            "search_plan": SearchPlan(
                title_variants=["Senior Veterinary Oncologist", "Veterinary Oncology Doctor"],
                location="Bemidji",
                country_code="us",
                max_days_old=30,
                target_postings=50,
            ).model_dump(),
            "run_notes": [],
        }

        update = node(state)
        self.assertEqual(route_after_fetch(state), "broaden_search")
        self.assertEqual(update["location"], "Minneapolis")
        self.assertEqual(update["search_plan"]["max_days_old"], 60)
        self.assertIsNone(update["seniority"])
        self.assertEqual(update["retry_count"], 1)

    def test_no_salary_data_returns_empty_statistics_without_crashing(self):
        summary, notes = analyze_salaries(
            [{"salary_min": None, "salary_max": None}], target_currency="INR"
        )

        self.assertIsNone(summary["annual_salary_median"])
        self.assertEqual(summary["salary_disclosure_percent"], 0.0)
        self.assertEqual(summary["salary_sample_count"], 0)
        self.assertTrue(notes)

    def test_adzuna_timeout_returns_a_safe_tool_error(self):
        with (
            patch.object(
                adzuna_tools,
                "load_settings",
                return_value=Settings("app-id", "app-key", "llm-key", "model"),
            ),
            patch.object(adzuna_tools.requests, "get", side_effect=requests.Timeout),
        ):
            result = adzuna_tools.search_adzuna_jobs.invoke(
                {"title": "Data Analyst", "location": "Bangalore", "country": "in"}
            )

        self.assertFalse(result["ok"])
        self.assertIn("timed out", result["error"])

    def test_adzuna_429_retries_three_times_then_returns_safe_error(self):
        response = type("RateLimitedResponse", (), {"status_code": 429})()
        with (
            patch.object(
                adzuna_tools,
                "load_settings",
                return_value=Settings("app-id", "app-key", "llm-key", "model"),
            ),
            patch.object(adzuna_tools.requests, "get", return_value=response) as get_mock,
            patch.object(adzuna_tools.time, "sleep"),
        ):
            result = adzuna_tools.search_adzuna_jobs.invoke(
                {"title": "Data Analyst", "location": "Bangalore", "country": "in"}
            )

        self.assertEqual(get_mock.call_count, 4)
        self.assertFalse(result["ok"])
        self.assertIn("HTTP 429", result["error"])

    def test_over_200_postings_are_skill_analyzed_in_batches_of_50(self):
        def analyze_batch(schema, messages):
            payload = json.loads(messages[-1].content)
            postings = payload["postings"]
            model.batch_sizes.append(len(postings))
            return BatchAnalysis(
                posting_skills=[
                    PostingSkillExtraction(
                        posting_id=posting["posting_id"],
                        skills=["JS", "JavaScript", "Python", "Python"],
                    )
                    for posting in postings
                ]
            )

        model = _FakeModel(handler=analyze_batch)
        node = make_skills_analysis_node(model)
        postings = [
            {"id": f"posting-{index}", "title": "Data Analyst", "description": "Python and JavaScript"}
            for index in range(201)
        ]

        result = node({"postings": postings, "role": "Data Analyst", "run_notes": []})
        skill_summary = result["analysis_results"]["skills"]
        skill_counts = {item["skill"]: item["count"] for item in skill_summary["top_skills"]}

        self.assertEqual(model.batch_sizes, [50, 50, 50, 50, 1])
        self.assertEqual(skill_counts["JavaScript"], 201)
        self.assertEqual(skill_counts["Python"], 201)
        self.assertTrue(any("Send API" in note for note in result["run_notes"]))


if __name__ == "__main__":
    unittest.main()
