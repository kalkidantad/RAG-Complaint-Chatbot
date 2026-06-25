"""Embedding model wrapper for semantic search."""

from functools import lru_cache

from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_MODEL


@lru_cache(maxsize=1)
def get_embedding_model(model_name: str = EMBEDDING_MODEL) -> SentenceTransformer:
    """Load and cache the sentence-transformers embedding model."""
    return SentenceTransformer(model_name)


def embed_texts(texts: list[str], model_name: str = EMBEDDING_MODEL, batch_size: int = 64):
    """Embed a list of texts; returns a numpy array of shape (n, dim)."""
    if not texts:
        return []
    model = get_embedding_model(model_name)
    return model.encode(texts, batch_size=batch_size, show_progress_bar=len(texts) > 100)


def embed_query(query: str, model_name: str = EMBEDDING_MODEL):
    """Embed a single query string."""
    model = get_embedding_model(model_name)
    return model.encode([query], show_progress_bar=False)[0]
