#!/usr/bin/env python3
"""Run qualitative RAG evaluation and print a markdown table."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import sys
from pathlib import Path

from src.evaluation import EVALUATION_QUESTIONS, format_sources_for_ui
from src.rag import ComplaintRAG


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate RAG pipeline")
    parser.add_argument(
        "--store-dir",
        type=Path,
        default=None,
        help="Chroma persist directory (defaults to full store)",
    )
    parser.add_argument(
        "--use-sample",
        action="store_true",
        help="Use Task 2 sample vector store",
    )
    args = parser.parse_args()

    from src.config import SAMPLE_VECTOR_STORE_DIR, VECTOR_STORE_DIR

    persist = args.store_dir or (
        SAMPLE_VECTOR_STORE_DIR if args.use_sample else VECTOR_STORE_DIR
    )
    if not Path(persist).exists():
        print(
            f"Vector store not found: {persist}\n"
            "Run scripts/build_vector_store.py or scripts/import_prebuilt_store.py",
            file=sys.stderr,
        )
        return 1

    rag = ComplaintRAG(persist_directory=str(persist))
    print("| Question | Generated Answer | Retrieved Sources | Quality Score | Comments |")
    print("| --- | --- | --- | --- | --- |")

    for question in EVALUATION_QUESTIONS:
        response = rag.ask(question)
        source_preview = ""
        if response.sources:
            s = response.sources[0]
            meta = s.get("metadata", {})
            source_preview = (
                f"{meta.get('product_category', '')} — "
                f"{meta.get('issue', '')}: {s.get('text', '')[:120]}..."
            )
        answer = response.answer.replace("|", "/").replace("\n", " ")
        source_preview = source_preview.replace("|", "/").replace("\n", " ")
        print(
            f"| {question} | {answer[:200]}... | {source_preview[:150]}... "
            f"| _fill 1-5_ | _manual review_ |"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
