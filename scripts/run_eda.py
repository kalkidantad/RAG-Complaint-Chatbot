#!/usr/bin/env python3
"""Task 1: Run EDA and save filtered, cleaned complaints."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import COMPLAINTS_CSV_PATH, FILTERED_COMPLAINTS_PATH, PROCESSED_DATA_DIR
from src.preprocessing import (
    load_complaints_csv,
    narrative_eda_summary,
    preprocess_complaints,
)


def plot_eda(df: pd.DataFrame, output_dir: Path) -> None:
    """Save EDA visualizations."""
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 5))
    product_counts = df["Product"].value_counts()
    sns.barplot(x=product_counts.index, y=product_counts.values)
    plt.xticks(rotation=45, ha="right")
    plt.title("Complaint Count by Product")
    plt.tight_layout()
    plt.savefig(output_dir / "product_distribution.png", dpi=150)
    plt.close()

    plt.figure(figsize=(10, 5))
    sns.histplot(df["word_count"], bins=50, kde=True)
    plt.title("Consumer Narrative Word Count Distribution")
    plt.xlabel("Word count")
    plt.tight_layout()
    plt.savefig(output_dir / "narrative_word_count.png", dpi=150)
    plt.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="EDA and preprocessing for CFPB data")
    parser.add_argument(
        "--input",
        type=Path,
        default=COMPLAINTS_CSV_PATH,
        help="Path to raw CFPB CSV",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=FILTERED_COMPLAINTS_PATH,
        help="Path for filtered output CSV",
    )
    parser.add_argument(
        "--nrows",
        type=int,
        default=None,
        help="Optional row limit for quick runs",
    )
    args = parser.parse_args()

    if not args.input.exists():
        print(
            f"Input not found: {args.input}\n"
            "Run: python scripts/download_data.py\n"
            "Or place complaints.csv in data/raw/",
            file=sys.stderr,
        )
        return 1

    print(f"Loading data from {args.input}...")
    raw = load_complaints_csv(str(args.input), nrows=args.nrows)
    summary = narrative_eda_summary(raw)
    print(json.dumps(summary, indent=2))

    processed = preprocess_complaints(raw)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    processed.to_csv(args.output, index=False)
    print(f"Saved {len(processed):,} filtered complaints to {args.output}")

    plot_eda(processed, PROCESSED_DATA_DIR)
    print(f"Saved EDA plots to {PROCESSED_DATA_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
