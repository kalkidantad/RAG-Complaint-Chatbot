# RAG Complaint Chatbot

Intelligent complaint analysis for CrediTrust Financial — a RAG-powered chatbot that turns CFPB customer feedback into actionable insights for product, support, and compliance teams.

## Project Structure

```
rag-complaint-chatbot/
├── app.py                    # Gradio chat interface (Task 4)
├── data/
│   ├── raw/                  # Raw CFPB CSV
│   └── processed/            # EDA plots and intermediates
├── scripts/
│   ├── download_data.py      # Download full CFPB dataset
│   ├── run_eda.py            # Task 1 preprocessing
│   ├── build_vector_store.py # Task 2 sample index
│   ├── import_prebuilt_store.py  # Task 3 full index import
│   └── run_evaluation.py     # Task 3 qualitative evaluation
├── src/                      # Core library modules
├── vector_store/             # Persisted ChromaDB indexes
├── notebooks/                # Jupyter notebooks
└── tests/                    # Unit tests
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Optional: set `HF_TOKEN` for Hugging Face Inference API (Mistral) with streaming support.

## Task 1 — EDA & Preprocessing

```bash
# Download full dataset (~8.9 GB)
python scripts/download_data.py

# Or use the included sample for quick testing
python scripts/run_eda.py --input data/raw/sample_complaints.csv

# Full run (after download)
python scripts/run_eda.py --input data/raw/complaints.csv
```

Outputs:
- `data/filtered_complaints.csv` — cleaned, filtered complaints
- `data/processed/*.png` — EDA visualizations

## Task 2 — Chunking, Embedding & Indexing

Build a stratified sample index (10K–15K complaints):

```bash
python scripts/build_vector_store.py --sample-size 12000
```

Uses:
- **Chunk size:** 500 characters, **overlap:** 50
- **Embedding model:** `sentence-transformers/all-MiniLM-L6-v2`
- **Vector DB:** ChromaDB in `vector_store/sample/`

## Task 3 — RAG Pipeline & Evaluation

Import the academy pre-built full-scale embeddings:

```bash
# Place complaint_embeddings.parquet in data/
python scripts/import_prebuilt_store.py
```

Run evaluation (fills a markdown table for your report):

```bash
python scripts/run_evaluation.py
python scripts/run_evaluation.py --use-sample   # Task 2 store
```

Core modules: `src/rag.py`, `src/prompts.py`, `src/vector_store.py`

## Task 4 — Interactive UI

```bash
python app.py
```

Features:
- Natural-language question input
- Grounded answers with retrieved source excerpts
- Clear conversation button
- Optional streaming (with `HF_TOKEN`)

## Testing

```bash
pytest tests/ -v
```

## Technical Choices

| Component | Choice | Rationale |
|-----------|--------|-----------|
| Embeddings | all-MiniLM-L6-v2 | Fast, 384-dim, strong semantic search baseline |
| Vector store | ChromaDB | Simple persistence, metadata filtering |
| Chunking | LangChain RecursiveCharacterTextSplitter | Handles long narratives with overlap |
| LLM | flan-t5-base (local) or Mistral via HF API | Local default; API for better quality |
| UI | Gradio | Lightweight chat UI with source display |

## Report Checklist

- [ ] Task 1: EDA summary (2–3 paragraphs) + `filtered_complaints.csv`
- [ ] Task 2: Sampling strategy, chunking justification, embedding model rationale
- [ ] Task 3: Evaluation table with 5–10 questions and quality scores
- [ ] Task 4: App screenshots/GIF
- [ ] Medium-style final blog post

## Data Sources

- [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/)
- Pre-built embeddings: `complaint_embeddings.parquet` (provided by 10 Academy)
