"""Evaluation helpers and UI formatting (no heavy ML dependencies)."""

from typing import Any

EVALUATION_QUESTIONS = [
    "Why are customers unhappy with credit cards?",
    "What billing issues do personal loan customers report most often?",
    "What fraud-related complaints appear in money transfer products?",
    "Which savings account issues mention fees or interest rates?",
    "How do customers describe problems with customer service across products?",
    "What unauthorized transaction complaints show up for credit cards?",
    "Are there recurring themes in loan servicing complaints?",
    "What do money transfer complaints say about delays or failed transfers?",
]


def format_sources_for_ui(sources: list[dict[str, Any]], max_sources: int = 3) -> str:
    """Markdown-friendly source display for Gradio."""
    if not sources:
        return "_No sources retrieved._"

    lines = ["### Retrieved Sources\n"]
    for i, src in enumerate(sources[:max_sources], start=1):
        meta = src.get("metadata", {})
        text = src.get("text", "")
        snippet = text[:500] + ("..." if len(text) > 500 else "")
        lines.append(
            f"**Source {i}** — {meta.get('product_category', 'Unknown')} | "
            f"{meta.get('issue', 'N/A')} | {meta.get('company', 'N/A')}\n\n"
            f"> {snippet}\n"
        )
    return "\n".join(lines)
