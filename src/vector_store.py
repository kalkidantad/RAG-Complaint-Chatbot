"""ChromaDB vector store helpers for complaint chunks."""

from pathlib import Path
from typing import Any

import chromadb
import pandas as pd

from src.chunking import TextChunk, chunk_dataframe, create_text_splitter
from src.config import CHROMA_COLLECTION_NAME, EMBEDDING_MODEL, VECTOR_STORE_DIR
from src.embedding import embed_texts, get_embedding_model


def _chunk_to_metadata(chunk: TextChunk) -> dict[str, Any]:
    return {
        "complaint_id": chunk.complaint_id,
        "product_category": chunk.product_category,
        "product": chunk.metadata.get("product", ""),
        "issue": chunk.metadata.get("issue", ""),
        "sub_issue": chunk.metadata.get("sub_issue", ""),
        "company": chunk.metadata.get("company", ""),
        "state": chunk.metadata.get("state", ""),
        "date_received": chunk.metadata.get("date_received", ""),
        "chunk_index": chunk.chunk_index,
        "total_chunks": chunk.total_chunks,
    }


def get_chroma_client(persist_directory: Path | str = VECTOR_STORE_DIR):
    """Return a persistent Chroma client."""
    path = Path(persist_directory)
    path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(path))


def build_chroma_index(
    chunks: list[TextChunk],
    persist_directory: Path | str = VECTOR_STORE_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
    batch_size: int = 512,
) -> chromadb.Collection:
    """Embed chunks and persist them in ChromaDB."""
    client = get_chroma_client(persist_directory)
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine", "embedding_model": EMBEDDING_MODEL},
    )

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        texts = [c.text for c in batch]
        embeddings = embed_texts(texts).tolist()
        ids = [
            f"{c.complaint_id}_{c.chunk_index}" for c in batch
        ]
        metadatas = [_chunk_to_metadata(c) for c in batch]
        collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    return collection


def load_chroma_collection(
    persist_directory: Path | str = VECTOR_STORE_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
) -> chromadb.Collection:
    """Load an existing Chroma collection."""
    client = get_chroma_client(persist_directory)
    return client.get_collection(name=collection_name)


def similarity_search(
    query: str,
    collection: chromadb.Collection,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Retrieve top-k chunks for a query."""
    from src.embedding import embed_query

    query_embedding = embed_query(query).tolist()
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    hits: list[dict[str, Any]] = []
    if not results["documents"] or not results["documents"][0]:
        return hits

    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        hits.append(
            {
                "text": doc,
                "metadata": meta,
                "distance": dist,
            }
        )
    return hits


def import_prebuilt_parquet(
    parquet_path: Path | str,
    persist_directory: Path | str = VECTOR_STORE_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
    batch_size: int = 1000,
) -> chromadb.Collection:
    """Load the academy pre-built embeddings parquet into ChromaDB."""
    df = pd.read_parquet(parquet_path)
    client = get_chroma_client(persist_directory)
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine", "embedding_model": EMBEDDING_MODEL},
    )

    text_col = "text" if "text" in df.columns else "chunk_text"
    embed_col = "embedding" if "embedding" in df.columns else "embeddings"

    for start in range(0, len(df), batch_size):
        batch = df.iloc[start : start + batch_size]
        ids = [
            f"{row.get('complaint_id', start + i)}_{row.get('chunk_index', i)}"
            for i, row in enumerate(batch.to_dict(orient="records"))
        ]
        documents = batch[text_col].astype(str).tolist()
        embeddings = batch[embed_col].tolist()
        metadatas = batch.drop(columns=[text_col, embed_col], errors="ignore").to_dict(
            orient="records"
        )
        collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    return collection


def build_index_from_dataframe(df, persist_directory: Path | str = VECTOR_STORE_DIR):
    """End-to-end: chunk dataframe and build Chroma index."""
    splitter = create_text_splitter()
    chunks = chunk_dataframe(df, splitter)
    return build_chroma_index(chunks, persist_directory=persist_directory)


def ensure_embedding_model_loaded():
    """Warm up embedding model (useful before first query)."""
    get_embedding_model()
