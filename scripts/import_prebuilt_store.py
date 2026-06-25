#!/usr/bin/env python3
"""Import pre-built complaint embeddings parquet into ChromaDB (Task 3)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import sys
from pathlib import Path

from src.config import PREBUILT_EMBEDDINGS_PATH, VECTOR_STORE_DIR
from src.vector_store import import_prebuilt_parquet


def main() -> int:
    parser = argparse.ArgumentParser(description="Import pre-built embeddings")
    parser.add_argument(
        "--parquet",
        type=Path,
        default=PREBUILT_EMBEDDINGS_PATH,
        help="Path to complaint_embeddings.parquet",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=VECTOR_STORE_DIR,
        help="ChromaDB persist directory",
    )
    args = parser.parse_args()

    if not args.parquet.exists():
        print(
            f"Parquet file not found: {args.parquet}\n"
            "Place the academy-provided complaint_embeddings.parquet in data/",
            file=sys.stderr,
        )
        return 1

    print(f"Importing {args.parquet} into ChromaDB at {args.output_dir}...")
    import_prebuilt_parquet(args.parquet, persist_directory=args.output_dir)
    print("Import complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
