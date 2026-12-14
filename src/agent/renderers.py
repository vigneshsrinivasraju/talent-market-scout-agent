"""Save a validated market brief as JSON and readable Markdown."""

import json
from pathlib import Path
from typing import Any

from .models import MarketBrief


ASSUMPTION_MARKERS = (
    "assum",
    "default",
    "proceeding with",
    "treated as annual",
    "using inr",
)


def save_brief_json(brief: MarketBrief | dict[str, Any], path: str | Path) -> Path:
    """Write the Pydantic brief as UTF-8 JSON and return the saved path."""
    validated_brief = _as_market_brief(brief)
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(validated_brief.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return output_path


def save_brief_markdown(
    final_state: dict[str, Any], path: str | Path
) -> Path:
    """Render the brief with its Q&A and run context, then save Markdown."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_brief_markdown(final_state), encoding="utf-8")
    return output_path


def save_brief_files(
    final_state: dict[str, Any], output_dir: str | Path
) -> tuple[Path, Path]:
    """Save brief.json and brief.md together in the requested output directory."""
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    brief = _as_market_brief(final_state.get("brief"))
    json_path = save_brief_json(brief, folder / "brief.json")
    markdown_path = save_brief_markdown(final_state, folder / "brief.md")
    return json_path, markdown_path


def render_brief_markdown(
    final_state: dict[str, Any], brief: MarketBrief | None = None
) -> str:
    """Build a readable report from the validated brief and final graph state."""
    if brief is None:
        brief = _as_market_brief(final_state.get("brief"))

    notes = list(final_state.get("run_notes") or brief.run_notes)
    questions = list(final_state.get("clarifying_questions") or [])
    answers = final_state.get("user_answers") or {}
    analysis = final_state.get("analysis_results") or {}
    demand = analysis.get("demand") or {}
    salary = analysis.get("salary") or {}
    skills = analysis.get("skills") or {}
    postings = final_state.get("postings") or []
    analyzed_count = _safe_count(
        demand.get("relevant_posting_count"),
        sum(isinstance(posting, dict) for posting in postings),
    )
    assumptions = _extract_assumptions(notes)

    lines = [
        "# Talent Market Brief",
        "",
        "## Summary",
        "",
        _markdown_text(brief.summary),
        "",
        "## Insights",
        "",
        "| Finding | Confidence | Supporting postings |",
        "| --- | --- | ---: |",
    ]
    if brief.insights:
        for insight in brief.insights:
            lines.append(
                f"| {_markdown_text(insight.text)} | {insight.confidence} | {insight.posting_count} |"
            )
    else:
        lines.append("| No insights were reported. | Low | 0 |")

    lines.extend(["", "## Recommendations", ""])
    if brief.recommendations:
        for index, recommendation in enumerate(brief.recommendations, start=1):
            skills_text = ", ".join(_markdown_text(skill) for skill in recommendation.top_skills)
            lines.extend(
                [
                    f"### {index}. {_markdown_text(recommendation.job_title)}",
                    "",
                    f"- Salary band: {_markdown_text(recommendation.salary_band)}",
                    f"- Top skills: {skills_text or 'None listed'}",
                    "",
                ]
            )
    else:
        lines.append("No recommendations were reported.")

    lines.extend(
        [
            "## Hiring outlook",
            "",
            f"**{brief.outlook.rating}.** {_markdown_text(brief.outlook.reason)}",
            "",
            "## Clarification questions and answers",
            "",
            "| Question asked | Answer given |",
            "| --- | --- |",
        ]
    )
    if questions:
        for question in questions:
            answer = answers.get(question, "[no answer recorded]")
            lines.append(f"| {_markdown_text(question)} | {_markdown_text(answer)} |")
    elif answers:
        for question, answer in answers.items():
            lines.append(f"| {_markdown_text(question)} | {_markdown_text(answer)} |")
    else:
        lines.append("| No clarification questions were needed. | — |")

    lines.extend(
        [
            "",
            "## Postings analysed",
            "",
            f"- Relevant postings analysed: {analyzed_count}",
        ]
    )
    if "salary_sample_count" in salary:
        lines.append(f"- Postings in the normalized salary sample: {_safe_count(salary.get('salary_sample_count'), 0)}")
    if "postings_with_skills" in skills:
        lines.append(f"- Postings with extracted skills: {_safe_count(skills.get('postings_with_skills'), 0)}")

    lines.extend(["", "## Assumptions", ""])
    if assumptions:
        lines.extend(f"- {_markdown_text(note)}" for note in assumptions)
    else:
        lines.append("No additional assumptions were recorded.")

    lines.extend(["", "## Run notes", ""])
    if notes:
        lines.extend(f"- {_markdown_text(note)}" for note in notes)
    else:
        lines.append("No run notes were recorded.")
    return "\n".join(lines).rstrip() + "\n"


def _as_market_brief(value: MarketBrief | dict[str, Any] | None) -> MarketBrief:
    """Validate either a model instance or the serialized graph state value."""
    if value is None:
        raise ValueError("The final graph state does not contain a market brief.")
    return MarketBrief.model_validate(value)


def _extract_assumptions(notes: list[str]) -> list[str]:
    """Pull explicit defaults and assumptions into a Markdown section for visibility."""
    return [
        note
        for note in notes
        if any(marker in note.casefold() for marker in ASSUMPTION_MARKERS)
    ]


def _safe_count(value: Any, fallback: int) -> int:
    """Use a non-negative integer when an analysis count is present."""
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return fallback


def _markdown_text(value: Any) -> str:
    """Keep generated and user-provided text from breaking Markdown tables or rows."""
    text = str(value).replace("\r", " ").replace("\n", " ").strip()
    return text.replace("|", "\\|")
