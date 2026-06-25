#!/usr/bin/env python3
"""Task 2: Chunk, embed, and index a stratified complaint sample."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import sys
from pathlib import Path

import pandas as pd

from src.config import (
    FILTERED_COMPLAINTS_PATH,
    RANDOM_SEED,
    SAMPLE_MAX_SIZE,
    SAMPLE_MIN_SIZE,
    SAMPLE_VECTOR_STORE_DIR,
)
from src.preprocessing import stratified_sample
from src.vector_store import build_index_from_dataframe


def main() -> int:
    parser = argparse.ArgumentParser(description="Build sample vector store")
    parser.add_argument(
        "--input",
        type=Path,
        default=FILTERED_COMPLAINTS_PATH,
        help="Filtered complaints CSV",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SAMPLE_VECTOR_STORE_DIR,
        help="ChromaDB persist directory",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=SAMPLE_MIN_SIZE,
        help=f"Stratified sample size ({SAMPLE_MIN_SIZE}-{SAMPLE_MAX_SIZE})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help="Random seed for stratified sampling",
    )
    args = parser.parse_args()

    if not args.input.exists():
        print(
            f"Filtered data not found: {args.input}\nRun: python scripts/run_eda.py",
            file=sys.stderr,
        )
        return 1

    if not (SAMPLE_MIN_SIZE <= args.sample_size <= SAMPLE_MAX_SIZE):
        print(
            f"Sample size should be between {SAMPLE_MIN_SIZE} and {SAMPLE_MAX_SIZE}",
            file=sys.stderr,
        )
        return 1

    df = pd.read_csv(args.input, low_memory=False)
    sample = stratified_sample(df, n_samples=args.sample_size, random_state=args.seed)
    print(f"Sampled {len(sample):,} complaints (stratified by product)")
    print(sample["Product"].value_counts())

    print("Building Chroma index (this may take several minutes)...")
    build_index_from_dataframe(sample, persist_directory=args.output_dir)
    print(f"Vector store saved to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
