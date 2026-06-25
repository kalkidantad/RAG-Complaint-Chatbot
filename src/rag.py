"""RAG pipeline: retrieve relevant chunks and generate grounded answers."""

import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Generator, Iterator

from src.config import (
    CHROMA_COLLECTION_NAME,
    DEFAULT_LLM_MODEL,
    DEFAULT_TOP_K,
    HF_INFERENCE_MODEL,
    PREBUILT_EMBEDDINGS_PATH,
    SAMPLE_VECTOR_STORE_DIR,
    VECTOR_STORE_DIR,
)
from src.prompts import build_prompt, format_context
from src.evaluation import EVALUATION_QUESTIONS, format_sources_for_ui
from src.vector_store import (
    import_prebuilt_parquet,
    load_chroma_collection,
    similarity_search,
)


@dataclass
class RAGResponse:
    """Structured RAG output with answer and source chunks."""

    question: str
    answer: str
    sources: list[dict[str, Any]]
    prompt: str


class ComplaintRAG:
    """Retrieval-augmented generation over CFPB complaint chunks."""

    def __init__(
        self,
        persist_directory=str(VECTOR_STORE_DIR),
        collection_name: str = CHROMA_COLLECTION_NAME,
        top_k: int = DEFAULT_TOP_K,
        llm_model: str | None = None,
        use_hf_inference: bool | None = None,
    ):
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.top_k = top_k
        self.llm_model = llm_model or DEFAULT_LLM_MODEL
        self.use_hf_inference = (
            use_hf_inference
            if use_hf_inference is not None
            else bool(os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN"))
        )
        self._collection = None
        self._generator = None

    @property
    def collection(self):
        if self._collection is None:
            self._collection = load_chroma_collection(
                self.persist_directory, self.collection_name
            )
        return self._collection

    def retrieve(self, question: str, top_k: int | None = None) -> list[dict[str, Any]]:
        """Embed question and return top-k similar chunks."""
        return similarity_search(
            question,
            self.collection,
            top_k=top_k or self.top_k,
        )

    def _get_local_generator(self):
        if self._generator is None:
            from transformers import pipeline

            self._generator = pipeline(
                "text2text-generation",
                model=self.llm_model,
                max_new_tokens=256,
            )
        return self._generator

    def generate_answer(self, prompt: str) -> str:
        """Generate answer text from a filled prompt."""
        if self.use_hf_inference:
            return self._generate_hf_inference(prompt)
        return self._generate_local(prompt)

    def _generate_local(self, prompt: str) -> str:
        generator = self._get_local_generator()
        result = generator(prompt, max_new_tokens=256, do_sample=False)
        return result[0]["generated_text"].strip()

    def _generate_hf_inference(self, prompt: str) -> str:
        from huggingface_hub import InferenceClient

        token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
        client = InferenceClient(model=HF_INFERENCE_MODEL, token=token)
        response = client.text_generation(
            prompt,
            max_new_tokens=512,
            return_full_text=False,
        )
        return response.strip()

    def stream_answer(self, prompt: str) -> Iterator[str]:
        """Yield answer tokens/chunks when streaming is supported."""
        if self.use_hf_inference:
            from huggingface_hub import InferenceClient

            token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
            client = InferenceClient(model=HF_INFERENCE_MODEL, token=token)
            for token_text in client.text_generation(
                prompt,
                max_new_tokens=512,
                stream=True,
                return_full_text=False,
            ):
                yield token_text
            return

        answer = self._generate_local(prompt)
        yield answer

    def ask(self, question: str, top_k: int | None = None) -> RAGResponse:
        """Run full RAG pipeline for a question."""
        sources = self.retrieve(question, top_k=top_k)
        prompt = build_prompt(question, sources)
        answer = self.generate_answer(prompt)
        return RAGResponse(
            question=question,
            answer=answer,
            sources=sources,
            prompt=prompt,
        )

    def ask_stream(
        self, question: str, top_k: int | None = None
    ) -> Generator[str, None, RAGResponse]:
        """Stream tokens and return final structured response."""
        sources = self.retrieve(question, top_k=top_k)
        prompt = build_prompt(question, sources)
        parts: list[str] = []
        for token in self.stream_answer(prompt):
            parts.append(token)
            yield token
        answer = "".join(parts).strip()
        return RAGResponse(
            question=question,
            answer=answer,
            sources=sources,
            prompt=prompt,
        )


@lru_cache(maxsize=1)
def get_rag_pipeline(use_sample_store: bool = False) -> ComplaintRAG:
    """Singleton accessor for the app and scripts."""
    persist = str(SAMPLE_VECTOR_STORE_DIR if use_sample_store else VECTOR_STORE_DIR)
    return ComplaintRAG(persist_directory=persist)


def bootstrap_vector_store(
    use_prebuilt: bool = True,
    parquet_path=str(PREBUILT_EMBEDDINGS_PATH),
    persist_directory=str(VECTOR_STORE_DIR),
) -> None:
    """Import pre-built parquet or verify an existing Chroma collection exists."""
    if use_prebuilt and os.path.exists(parquet_path):
        import_prebuilt_parquet(parquet_path, persist_directory=persist_directory)
        return

    load_chroma_collection(persist_directory)


# Re-export for backward compatibility
__all__ = [
    "ComplaintRAG",
    "RAGResponse",
    "EVALUATION_QUESTIONS",
    "format_sources_for_ui",
    "get_rag_pipeline",
    "bootstrap_vector_store",
]
