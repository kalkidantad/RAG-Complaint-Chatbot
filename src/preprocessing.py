"""Text cleaning and dataset filtering for CFPB complaint narratives."""

import re
from typing import Iterable

import pandas as pd

from src.config import (
    COMPLAINT_ID_COLUMN,
    NARRATIVE_COLUMN,
    PRODUCT_COLUMN,
    TARGET_PRODUCTS,
)

# Common boilerplate phrases in CFPB narratives
BOILERPLATE_PATTERNS = [
    r"i am writing to file a complaint",
    r"i am filing a complaint",
    r"this is a complaint regarding",
    r"dear sir or madam",
    r"to whom it may concern",
    r"complaint against",
]


def clean_narrative(text: str) -> str:
    """Lowercase, strip boilerplate, and remove special characters."""
    if not isinstance(text, str) or not text.strip():
        return ""

    cleaned = text.lower().strip()

    for pattern in BOILERPLATE_PATTERNS:
        cleaned = re.sub(pattern, " ", cleaned, flags=re.IGNORECASE)

    cleaned = re.sub(r"[^a-z0-9\s\.\,\!\?\'\-]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def word_count(text: str) -> int:
    """Return word count for a narrative string."""
    if not isinstance(text, str) or not text.strip():
        return 0
    return len(text.split())


def filter_complaints(df: pd.DataFrame) -> pd.DataFrame:
    """Keep target products with non-empty narratives."""
    required = {PRODUCT_COLUMN, NARRATIVE_COLUMN}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    filtered = df[df[PRODUCT_COLUMN].isin(TARGET_PRODUCTS)].copy()
    filtered = filtered[filtered[NARRATIVE_COLUMN].notna()]
    filtered = filtered[filtered[NARRATIVE_COLUMN].astype(str).str.strip() != ""]
    return filtered.reset_index(drop=True)


def preprocess_complaints(df: pd.DataFrame) -> pd.DataFrame:
    """Filter, clean narratives, and add helper columns."""
    filtered = filter_complaints(df)
    filtered["narrative_clean"] = filtered[NARRATIVE_COLUMN].apply(clean_narrative)
    filtered = filtered[filtered["narrative_clean"].str.len() > 0]
    filtered["word_count"] = filtered["narrative_clean"].apply(word_count)
    return filtered.reset_index(drop=True)


def narrative_eda_summary(df: pd.DataFrame) -> dict:
    """Compute EDA metrics for complaint narratives."""
    has_narrative = df[NARRATIVE_COLUMN].notna() & (
        df[NARRATIVE_COLUMN].astype(str).str.strip() != ""
    )
    wc = df.loc[has_narrative, NARRATIVE_COLUMN].astype(str).apply(word_count)

    return {
        "total_rows": len(df),
        "with_narrative": int(has_narrative.sum()),
        "without_narrative": int((~has_narrative).sum()),
        "product_counts": df[PRODUCT_COLUMN].value_counts().to_dict(),
        "word_count_mean": float(wc.mean()) if len(wc) else 0.0,
        "word_count_median": float(wc.median()) if len(wc) else 0.0,
        "word_count_min": int(wc.min()) if len(wc) else 0,
        "word_count_max": int(wc.max()) if len(wc) else 0,
    }


def stratified_sample(
    df: pd.DataFrame,
    n_samples: int,
    product_column: str = PRODUCT_COLUMN,
    id_column: str = COMPLAINT_ID_COLUMN,
    random_state: int = 42,
) -> pd.DataFrame:
    """Sample complaints proportionally across product categories."""
    if len(df) <= n_samples:
        return df.copy()

    fractions = df[product_column].value_counts(normalize=True)
    samples = []
    for product, fraction in fractions.items():
        target_n = max(1, int(round(n_samples * fraction)))
        product_df = df[df[product_column] == product]
        take = min(target_n, len(product_df))
        samples.append(
            product_df.sample(n=take, random_state=random_state, replace=False)
        )

    sampled = pd.concat(samples, ignore_index=True)
    if len(sampled) > n_samples:
        sampled = sampled.sample(n=n_samples, random_state=random_state)
    elif len(sampled) < n_samples:
        remaining = df[~df[id_column].isin(sampled[id_column])]
        extra = min(n_samples - len(sampled), len(remaining))
        if extra > 0:
            sampled = pd.concat(
                [sampled, remaining.sample(n=extra, random_state=random_state)],
                ignore_index=True,
            )
    return sampled.reset_index(drop=True)


def load_complaints_csv(
    path: str,
    nrows: int | None = None,
    usecols: Iterable[str] | None = None,
    chunksize: int = 100_000,
) -> pd.DataFrame:
    """Load CFPB complaints CSV with optional row/column limits."""
    default_cols = [
        COMPLAINT_ID_COLUMN,
        "Date received",
        PRODUCT_COLUMN,
        "Sub-product",
        "Issue",
        "Sub-issue",
        "Company",
        "State",
        NARRATIVE_COLUMN,
    ]
    cols = list(usecols) if usecols else default_cols
    read_kwargs = {
        "usecols": lambda c: c in cols,
        "low_memory": False,
        "on_bad_lines": "warn",
    }
    if nrows is not None:
        return pd.read_csv(path, nrows=nrows, **read_kwargs)

    chunks: list[pd.DataFrame] = []
    try:
        for chunk in pd.read_csv(path, chunksize=chunksize, **read_kwargs):
            chunks.append(chunk)
    except pd.errors.ParserError as exc:
        if not chunks:
            raise
        print(
            f"Warning: CSV appears truncated ({exc}). "
            f"Using {sum(len(c) for c in chunks):,} complete rows."
        )
    if not chunks:
        return pd.read_csv(path, **read_kwargs)
    return pd.concat(chunks, ignore_index=True)
