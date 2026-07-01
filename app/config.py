"""
config.py — Central configuration loader
─────────────────────────────────────────
All settings come from .env so you never hard-code secrets.
python-dotenv reads the .env file and injects values into os.environ.
Then we read them here with os.getenv().
"""

import os
from dotenv import load_dotenv

# Load .env file into environment variables (does nothing if .env doesn't exist)
load_dotenv()


class Config:
    """
    Single source of truth for all project settings.
    Every other module imports from here — no magic strings scattered around.
    """

    # ── LLM Settings ──────────────────────────────────────────────────────
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "ollama")   # "ollama" or "openai"
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3.2")
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
    OPENAI_BASE_URL: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")

    # ── Vector Store Settings ─────────────────────────────────────────────
    VECTOR_STORE: str = os.getenv("VECTOR_STORE", "milvus")
    MILVUS_URI: str = os.getenv("MILVUS_URI", "./milvus_lite.db")
    MILVUS_COLLECTION: str = os.getenv("MILVUS_COLLECTION", "docuquery")

    # ── Embedding Settings ────────────────────────────────────────────────
    EMBEDDING_MODEL: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    EMBEDDING_DIMENSION: int = int(os.getenv("EMBEDDING_DIMENSION", "384"))

    # ── Chunking Settings ─────────────────────────────────────────────────
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "512"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))

    # ── Retrieval Settings ────────────────────────────────────────────────
    TOP_K_RESULTS: int = int(os.getenv("TOP_K_RESULTS", "5"))

    # ── File Paths ────────────────────────────────────────────────────────
    UPLOAD_DIR: str = os.path.join(os.path.dirname(__file__), "..", "data", "uploads")