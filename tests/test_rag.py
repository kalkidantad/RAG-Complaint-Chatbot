"""Tests for RAG utilities."""

from src.evaluation import EVALUATION_QUESTIONS, format_sources_for_ui


def test_evaluation_questions_not_empty():
    assert len(EVALUATION_QUESTIONS) >= 5


def test_format_sources_for_ui():
    sources = [
        {
            "text": "My transfer failed and money was not returned.",
            "metadata": {
                "product_category": "Money transfer, virtual currency, or money service",
                "issue": "Transfer issue",
                "company": "PayCo",
            },
        }
    ]
    md = format_sources_for_ui(sources)
    assert "PayCo" in md
    assert "transfer failed" in md
