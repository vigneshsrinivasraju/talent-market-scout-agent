"""Interactive command-line runner for clarification and final brief output."""

import argparse
from pathlib import Path
from uuid import uuid4

from .graph import build_graph, resume_graph, start_graph
from .llm import create_chat_model
from .renderers import save_brief_files


def main() -> int:
    """Start a graph run, answer any interrupts, and save its brief files."""
    parser = argparse.ArgumentParser(description="Scout a talent market with Adzuna job postings.")
    parser.add_argument("--request", help="Hiring request; if omitted, the CLI asks for one.")
    parser.add_argument(
        "--output-dir",
        help="Output folder; defaults to outputs/runs/<thread-id>.",
    )
    args = parser.parse_args()

    raw_request = (args.request or input("Hiring request: ")).strip()
    if not raw_request:
        parser.error("A non-empty hiring request is required.")

    try:
        app = build_graph(create_chat_model())
        thread_id = uuid4().hex
        result = start_graph(app, raw_request, thread_id)

        while True:
            questions = _pending_questions(result)
            if not questions:
                break
            answers: dict[str, str] = {}
            for question in questions:
                print(f"\nClarification: {question}")
                answers[question] = input("Your answer: ").strip()
            result = resume_graph(app, thread_id, answers)

        brief = result.get("brief")
        if not brief:
            raise RuntimeError("The graph finished without producing a market brief.")
        output_dir = Path(args.output_dir) if args.output_dir else Path("outputs") / "runs" / thread_id
        json_path, markdown_path = save_brief_files(result, output_dir)
        print(f"\n{brief['summary']}")
        print(f"Saved JSON: {json_path}")
        print(f"Saved Markdown: {markdown_path}")
        return 0
    except (RuntimeError, ValueError) as exc:
        print(f"Could not complete the market scan: {exc}")
        return 1
    except Exception as exc:
        # Show only the exception type because provider errors can contain request details.
        print(f"The market scan failed ({type(exc).__name__}). Check the API settings and try again.")
        return 1


def _pending_questions(result: dict) -> list[str]:
    """Read unanswered questions from LangGraph's interrupt payload."""
    for interrupt_item in result.get("__interrupt__", ()):
        payload = getattr(interrupt_item, "value", None)
        if isinstance(payload, dict):
            questions = payload.get("questions", [])
            if isinstance(questions, list):
                return [str(question) for question in questions]
    return []


if __name__ == "__main__":
    raise SystemExit(main())
