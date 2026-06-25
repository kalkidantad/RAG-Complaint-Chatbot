"""Tests for chunking and prompt formatting."""

from src.chunking import chunk_complaint_row, create_text_splitter
from src.prompts import build_prompt, format_context


def test_chunk_complaint_row_splits_long_text():
    row = {
        "Complaint ID": "123",
        "Product": "Credit card",
        "narrative_clean": "word " * 300,
        "Issue": "Billing dispute",
        "Sub-issue": "Late fee",
        "Company": "Test Bank",
        "State": "CA",
        "Date received": "2024-01-01",
    }
    splitter = create_text_splitter(chunk_size=100, chunk_overlap=10)
    chunks = chunk_complaint_row(row, splitter)
    assert len(chunks) > 1
    assert chunks[0].complaint_id == "123"
    assert chunks[0].product_category == "Credit card"


def test_build_prompt_includes_question_and_context():
    chunks = [
        {
            "text": "I was charged an unauthorized fee.",
            "metadata": {
                "product_category": "Credit card",
                "issue": "Fees",
                "company": "ABC Bank",
            },
        }
    ]
    prompt = build_prompt("Why are fees a problem?", chunks)
    assert "Why are fees a problem?" in prompt
    assert "unauthorized fee" in prompt
    assert "CrediTrust" in prompt


def test_format_context_empty():
    assert "No relevant" in format_context([])
