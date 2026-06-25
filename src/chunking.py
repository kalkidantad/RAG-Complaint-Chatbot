"""Text chunking utilities for complaint narratives."""

from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CHUNK_OVERLAP, CHUNK_SIZE


@dataclass
class TextChunk:
    """A chunk of complaint text with traceability metadata."""

    text: str
    complaint_id: str
    product_category: str
    chunk_index: int
    total_chunks: int
    metadata: dict


def create_text_splitter(
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> RecursiveCharacterTextSplitter:
    """Build a recursive character splitter tuned for complaint narratives."""
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def chunk_complaint_row(row: dict, splitter: RecursiveCharacterTextSplitter) -> list[TextChunk]:
    """Split one complaint row into indexed chunks with metadata."""
    text = row.get("narrative_clean") or row.get("Consumer complaint narrative", "")
    if not text or not str(text).strip():
        return []

    pieces = splitter.split_text(str(text))
    total = len(pieces)
    complaint_id = str(row.get("Complaint ID", ""))
    product = str(row.get("Product", ""))

    base_meta = {
        "product": str(row.get("Sub-product", "")),
        "issue": str(row.get("Issue", "")),
        "sub_issue": str(row.get("Sub-issue", "")),
        "company": str(row.get("Company", "")),
        "state": str(row.get("State", "")),
        "date_received": str(row.get("Date received", "")),
    }

    return [
        TextChunk(
            text=piece,
            complaint_id=complaint_id,
            product_category=product,
            chunk_index=i,
            total_chunks=total,
            metadata=base_meta,
        )
        for i, piece in enumerate(pieces)
    ]


def chunk_dataframe(df, splitter: RecursiveCharacterTextSplitter | None = None) -> list[TextChunk]:
    """Chunk all complaints in a dataframe."""
    splitter = splitter or create_text_splitter()
    all_chunks: list[TextChunk] = []
    for row in df.to_dict(orient="records"):
        all_chunks.extend(chunk_complaint_row(row, splitter))
    return all_chunks
