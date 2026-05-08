"""
helpers.py — Utility Functions
────────────────────────────────
Small helper functions used across the project.
Keeping these here prevents duplication and keeps other files clean.
"""

import os
import logging
import tempfile
from typing import Optional

logger = logging.getLogger(__name__)


def setup_logging(level: str = "INFO") -> None:
    """
    Configure logging for the entire application.
    Call this once at startup (in main.py or streamlit_app.py).

    Args:
        level: Logging level as string ("DEBUG", "INFO", "WARNING", etc.)
    """
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def save_uploaded_file(uploaded_file, upload_dir: str) -> str:
    """
    Save a Streamlit UploadedFile object to disk.

    Streamlit's file uploader returns a special object (not a real file).
    We need to write its bytes to a temporary file so other modules can read it.

    Args:
        uploaded_file: Streamlit UploadedFile object.
        upload_dir:    Directory to save the file in.

    Returns:
        Absolute path to the saved file.
    """
    os.makedirs(upload_dir, exist_ok=True)

    file_path = os.path.join(upload_dir, uploaded_file.name)

    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    logger.info(f"Saved uploaded file: {file_path}")
    return file_path


def format_similarity_score(score: float) -> str:
    """
    Convert a raw L2 distance score into a human-readable similarity %.

    L2 distance: 0 = identical, higher = more different
    We map this to a 0–100% scale with a simple formula.
    (This is approximate — just for display purposes in the UI.)

    Args:
        score: Raw L2 distance from Milvus.

    Returns:
        String like "87% match"
    """
    # Clamp score between 0 and 2 (max L2 distance for normalized vectors)
    clamped = max(0.0, min(score, 2.0))
    similarity_pct = (1.0 - clamped / 2.0) * 100
    return f"{similarity_pct:.0f}% match"


def truncate_text(text: str, max_chars: int = 300) -> str:
    """
    Truncate text for display in the UI.

    Args:
        text:      Full text string.
        max_chars: Maximum number of characters to show.

    Returns:
        Truncated string with "..." appended if needed.
    """
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "..."