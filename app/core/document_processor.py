"""
document_processor.py — PDF Loading & Text Chunking
─────────────────────────────────────────────────────
WHAT HAPPENS HERE:
  1. Load raw text from a PDF file using PyPDF
  2. Split the text into overlapping chunks

WHY CHUNKING?
  LLMs have a context window limit (e.g., 4096 tokens).
  We can't feed an entire 100-page PDF to the model.
  Chunking breaks the text into bite-sized pieces that:
    - Fit inside the LLM's context window
    - Can be individually embedded and searched
    - Allow precise retrieval of relevant sections

WHY OVERLAP?
  If a sentence spans two chunks, without overlap it gets split
  and loses meaning. Overlap ensures each chunk has enough
  context from the previous chunk to make sense on its own.
"""

import os
import logging
from typing import List

from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from app.config import Config

logger = logging.getLogger(__name__)


def load_pdf(file_path: str) -> str:
    """
    Extract all text from a PDF file.

    Args:
        file_path: Absolute or relative path to the PDF file.

    Returns:
        A single string containing all extracted text.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"PDF not found: {file_path}")

    reader = PdfReader(file_path)
    all_text = []

    for page_num, page in enumerate(reader.pages):
        text = page.extract_text()
        if text:  # Some pages (like image-only pages) return None
            all_text.append(text)
            logger.debug(f"Extracted page {page_num + 1}")

    full_text = "\n".join(all_text)
    logger.info(f"Loaded PDF '{file_path}' — {len(reader.pages)} pages, {len(full_text)} characters")
    return full_text


def chunk_text(text: str, source_name: str = "unknown") -> List[Document]:
    """
    Split text into overlapping chunks, each wrapped in a LangChain Document.

    A LangChain Document is just a container with:
        - page_content: the actual text chunk
        - metadata: extra info (like the source filename, chunk index)

    Args:
        text:        The raw text to split.
        source_name: Label for this document (usually the filename).

    Returns:
        List of LangChain Document objects.
    """
    # RecursiveCharacterTextSplitter is the most robust splitter.
    # It tries to split on "\n\n", then "\n", then " ", then character-by-character.
    # This ensures chunks never split in the middle of a word if avoidable.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=Config.CHUNK_SIZE,
        chunk_overlap=Config.CHUNK_OVERLAP,
        length_function=len,  # count characters, not tokens
    )

    raw_chunks = splitter.split_text(text)

    # Wrap each chunk in a Document object with metadata
    documents = [
        Document(
            page_content=chunk,
            metadata={
                "source": source_name,
                "chunk_index": i,
                "chunk_total": len(raw_chunks),
            },
        )
        for i, chunk in enumerate(raw_chunks)
    ]

    logger.info(f"Created {len(documents)} chunks from '{source_name}'")
    return documents


def process_pdf(file_path: str) -> List[Document]:
    """
    End-to-end pipeline: PDF → text → chunks.
    This is the main function other modules call.

    Args:
        file_path: Path to the PDF file.

    Returns:
        List of LangChain Document chunks ready for embedding.
    """
    source_name = os.path.basename(file_path)
    raw_text = load_pdf(file_path)
    chunks = chunk_text(raw_text, source_name=source_name)
    return chunks