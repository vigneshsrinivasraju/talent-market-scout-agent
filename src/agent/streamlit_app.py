"""Minimal Streamlit interface that resumes graph interrupts in the same session."""

import json
from pathlib import Path
from uuid import uuid4

import streamlit as st

from agent.graph import build_graph, resume_graph, start_graph
from agent.llm import create_chat_model
from agent.renderers import render_brief_markdown, save_brief_files


@st.cache_resource
def _get_graph():
    """Keep the MemorySaver-backed graph alive across Streamlit reruns."""
    return build_graph(create_chat_model())


def _pending_questions(result: dict) -> tuple[list[str], int]:
    """Read the active clarification form data from the graph's interrupt payload."""
    for interrupt_item in result.get("__interrupt__", ()):
        payload = getattr(interrupt_item, "value", None)
        if isinstance(payload, dict):
            questions = payload.get("questions", [])
            round_number = int(payload.get("round", 1))
            if isinstance(questions, list):
                return [str(question) for question in questions], round_number
    return [], 0


def main() -> None:
    """Render request intake, clarification forms, and the saved brief."""
    st.set_page_config(page_title="Talent Market Scout", page_icon="🧭")
    st.title("Talent Market Scout")
    st.write("Describe a role and location. The agent will ask if it needs more detail.")

    if st.button("Start a new search"):
        for key in ("scout_result", "scout_thread_id", "scout_saved_paths"):
            st.session_state.pop(key, None)

    if "scout_result" not in st.session_state:
        with st.form("request_form"):
            raw_request = st.text_area(
                "Hiring request",
                placeholder="For example: Data Analyst, Bangalore",
            )
            submitted = st.form_submit_button("Start market scan")
        if submitted:
            if not raw_request.strip():
                st.error("Enter a role and location to start.")
            else:
                try:
                    app = _get_graph()
                    thread_id = uuid4().hex
                    st.session_state["scout_thread_id"] = thread_id
                    st.session_state["scout_result"] = start_graph(app, raw_request, thread_id)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not start the market scan ({type(exc).__name__}). Check the API settings.")
        return

    result = st.session_state["scout_result"]
    questions, round_number = _pending_questions(result)
    if questions:
        st.subheader("A little more detail")
        thread_id = st.session_state["scout_thread_id"]
        with st.form(f"clarification_form_{round_number}"):
            answers = {
                question: st.text_input(
                    question,
                    key=f"answer_{thread_id}_{round_number}_{index}",
                )
                for index, question in enumerate(questions)
            }
            submitted = st.form_submit_button("Continue")
        if submitted:
            try:
                app = _get_graph()
                st.session_state["scout_result"] = resume_graph(
                    app,
                    st.session_state["scout_thread_id"],
                    answers,
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Could not resume the market scan ({type(exc).__name__}). Check the API settings.")
        return

    brief = result.get("brief")
    if not brief:
        st.error("The graph finished without producing a market brief.")
        return

    st.markdown(render_brief_markdown(result))
    st.json(brief)
    if "scout_saved_paths" not in st.session_state:
        output_dir = Path("outputs") / "streamlit" / st.session_state["scout_thread_id"]
        st.session_state["scout_saved_paths"] = save_brief_files(result, output_dir)
    json_path, markdown_path = st.session_state["scout_saved_paths"]
    st.caption(f"Saved files: {json_path} and {markdown_path}")
    st.download_button(
        "Download brief.json",
        data=json.dumps(brief, indent=2, ensure_ascii=False),
        file_name="brief.json",
        mime="application/json",
    )
    st.download_button(
        "Download brief.md",
        data=render_brief_markdown(result),
        file_name="brief.md",
        mime="text/markdown",
    )


if __name__ == "__main__":
    main()
