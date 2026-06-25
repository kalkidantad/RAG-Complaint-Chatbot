"""Tests for text preprocessing."""

import pandas as pd

from src.preprocessing import (
    clean_narrative,
    filter_complaints,
    preprocess_complaints,
    stratified_sample,
    word_count,
)


def test_clean_narrative_lowercases_and_strips_boilerplate():
    text = "I am writing to file a complaint about BILLING!!!"
    cleaned = clean_narrative(text)
    assert cleaned == cleaned.lower()
    assert "billing" in cleaned
    assert "complaint about" not in cleaned


def test_word_count():
    assert word_count("one two three") == 3
    assert word_count("") == 0


def test_filter_complaints_keeps_target_products_only():
    df = pd.DataFrame(
        {
            "Product": ["Credit card", "Mortgage", "Personal loan"],
            "Consumer complaint narrative": ["issue a", "issue b", "issue c"],
        }
    )
    filtered = filter_complaints(df)
    assert len(filtered) == 2
    assert set(filtered["Product"]) == {"Credit card", "Personal loan"}


def test_preprocess_adds_clean_narrative_and_word_count():
    df = pd.DataFrame(
        {
            "Complaint ID": [1],
            "Product": ["Credit card"],
            "Consumer complaint narrative": ["They charged me twice for the same purchase."],
        }
    )
    out = preprocess_complaints(df)
    assert "narrative_clean" in out.columns
    assert out.loc[0, "word_count"] > 0


def test_stratified_sample_respects_size():
    rows = []
    for product in ["Credit card", "Personal loan", "Savings account"]:
        for i in range(100):
            rows.append(
                {
                    "Complaint ID": f"{product}-{i}",
                    "Product": product,
                    "Consumer complaint narrative": f"complaint {i} about {product}",
                }
            )
    df = pd.DataFrame(rows)
    sample = stratified_sample(df, n_samples=30, random_state=42)
    assert len(sample) == 30
    assert sample["Product"].nunique() >= 2
