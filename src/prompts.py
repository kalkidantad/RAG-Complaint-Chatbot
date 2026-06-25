"""Prompt templates for the RAG generator."""

RAG_PROMPT_TEMPLATE = """You are a financial analyst assistant for CrediTrust Financial.
Your task is to answer questions about customer complaints using ONLY the retrieved
complaint excerpts below. Be concise, specific, and evidence-based.

Rules:
- Ground every claim in the provided context.
- Mention product categories or issue types when relevant.
- If the context does not contain enough information, say so clearly.
- Do not invent statistics, dates, or company names not present in the context.

Context:
{context}

Question: {question}

Answer:"""


def format_context(chunks: list[dict]) -> str:
    """Format retrieved chunks into a numbered context block."""
    if not chunks:
        return "No relevant complaint excerpts were retrieved."

    parts = []
    for i, chunk in enumerate(chunks, start=1):
        meta = chunk.get("metadata", {})
        header = (
            f"[Source {i}] Product: {meta.get('product_category', 'N/A')} | "
            f"Issue: {meta.get('issue', 'N/A')} | "
            f"Company: {meta.get('company', 'N/A')}"
        )
        parts.append(f"{header}\n{chunk.get('text', '')}")
    return "\n\n".join(parts)


def build_prompt(question: str, chunks: list[dict]) -> str:
    """Build the full RAG prompt from question and retrieved chunks."""
    context = format_context(chunks)
    return RAG_PROMPT_TEMPLATE.format(context=context, question=question)
