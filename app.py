"""Gradio chat interface for the CFPB complaint RAG system."""

import os

import gradio as gr

from src.evaluation import format_sources_for_ui
from src.rag import get_rag_pipeline


def _resolve_pipeline():
    """Use full store when available, otherwise fall back to sample store."""
    from src.config import SAMPLE_VECTOR_STORE_DIR, VECTOR_STORE_DIR

    if VECTOR_STORE_DIR.exists() and any(VECTOR_STORE_DIR.iterdir()):
        return get_rag_pipeline(use_sample_store=False)
    if SAMPLE_VECTOR_STORE_DIR.exists() and any(SAMPLE_VECTOR_STORE_DIR.iterdir()):
        return get_rag_pipeline(use_sample_store=True)
    raise gr.Error(
        "No vector store found. Run:\n"
        "  python scripts/build_vector_store.py   (Task 2 sample)\n"
        "  python scripts/import_prebuilt_store.py (full pre-built data)"
    )


def ask_question(message: str, history: list, use_streaming: bool):
    """Handle user question and return updated chat history."""
    if not message or not message.strip():
        yield history, ""
        return

    rag = _resolve_pipeline()
    sources = rag.retrieve(message)
    sources_md = format_sources_for_ui(sources)

    from src.prompts import build_prompt

    prompt = build_prompt(message, sources)

    if use_streaming and (os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")):
        history = history + [[message, ""]]
        parts = []
        for token in rag.stream_answer(prompt):
            parts.append(token)
            history[-1][1] = "".join(parts)
            yield history, sources_md
        return

    answer = rag.generate_answer(prompt)
    history = history + [[message, answer]]
    yield history, sources_md


def clear_chat():
    """Reset conversation and source panel."""
    return [], ""


def build_app() -> gr.Blocks:
    """Construct the Gradio UI."""
    with gr.Blocks(title="CrediTrust Complaint Analyst") as demo:
        gr.Markdown(
            """
            # CrediTrust Complaint Analyst
            Ask plain-English questions about customer complaints across credit cards,
            personal loans, savings accounts, and money transfers. Answers are grounded
            in retrieved complaint excerpts shown below each response.
            """
        )

        chatbot = gr.Chatbot(label="Conversation", height=420)
        question = gr.Textbox(
            label="Your question",
            placeholder='e.g. "Why are people unhappy with credit cards?"',
            lines=2,
        )
        use_streaming = gr.Checkbox(
            label="Stream response (requires HF_TOKEN for Mistral inference)",
            value=False,
        )
        sources = gr.Markdown(label="Retrieved Sources")

        with gr.Row():
            ask_btn = gr.Button("Ask", variant="primary")
            clear_btn = gr.Button("Clear")

        ask_btn.click(
            fn=ask_question,
            inputs=[question, chatbot, use_streaming],
            outputs=[chatbot, sources],
        ).then(lambda: "", outputs=question)

        question.submit(
            fn=ask_question,
            inputs=[question, chatbot, use_streaming],
            outputs=[chatbot, sources],
        ).then(lambda: "", outputs=question)

        clear_btn.click(fn=clear_chat, outputs=[chatbot, sources])

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch()
