"""Central configuration for the RAG complaint chatbot."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data paths
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
FILTERED_COMPLAINTS_PATH = PROJECT_ROOT / "data" / "filtered_complaints.csv"
PREBUILT_EMBEDDINGS_PATH = PROJECT_ROOT / "data" / "complaint_embeddings.parquet"
CFPB_DOWNLOAD_URL = "https://files.consumerfinance.gov/ccdb/complaints.csv"
# Primary local path (user download) with fallback to data/raw/
COMPLAINTS_CSV_PATH = PROJECT_ROOT / "data" / "complaints.csv"
if not COMPLAINTS_CSV_PATH.exists():
    COMPLAINTS_CSV_PATH = RAW_DATA_DIR / "complaints.csv"

# Vector store
VECTOR_STORE_DIR = PROJECT_ROOT / "vector_store"
CHROMA_COLLECTION_NAME = "complaint_chunks"
SAMPLE_VECTOR_STORE_DIR = VECTOR_STORE_DIR / "sample"

# Product categories aligned with CFPB product names
TARGET_PRODUCTS = [
    "Credit card",
    "Personal loan",
    "Savings account",
    "Money transfer, virtual currency, or money service",
]

# Text processing
NARRATIVE_COLUMN = "Consumer complaint narrative"
PRODUCT_COLUMN = "Product"
COMPLAINT_ID_COLUMN = "Complaint ID"

# Chunking (Task 2 defaults; matches pre-built store spec)
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# Embedding
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

# Retrieval
DEFAULT_TOP_K = 5

# Sampling (Task 2)
SAMPLE_MIN_SIZE = 10_000
SAMPLE_MAX_SIZE = 15_000
RANDOM_SEED = 42

# LLM
DEFAULT_LLM_MODEL = "google/flan-t5-base"
HF_INFERENCE_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"
