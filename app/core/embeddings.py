"""
embeddings.py — Embedding Model Loader
──────────────────────────────────────
WHAT ARE EMBEDDINGS?
  An embedding is a list of numbers (a vector) that represents
  the semantic meaning of a piece of text.

  Example:
    "The cat sat on the mat"  →  [0.12, -0.45, 0.89, ...]  (384 numbers)
    "A feline rested on a rug" → [0.11, -0.44, 0.87, ...]  (384 numbers)

  These two sentences are semantically similar, so their vectors are close
  in 384-dimensional space — that's the magic of embeddings!

WHY all-MiniLM-L6-v2?
  - MiniLM = "Mini Language Model" — optimized to be fast & small
  - L6 = 6 transformer layers (vs 12 in BERT-base — twice as fast!)
  - all- = trained on a massive "all" dataset of sentence pairs
  - Produces 384-dimension vectors (good balance of quality vs size)
  - Runs entirely locally — no API calls needed
  - One of the top performers on MTEB (Massive Text Embedding Benchmark)
  - Perfect for a portfolio project: real quality, beginner-friendly

HOW IT WORKS:
  Text → Tokenizer → Transformer layers → Mean Pooling → L2 Normalization → Vector
  (The normalization makes cosine similarity = dot product, saving compute)
"""

from langchain_community.embeddings import HuggingFaceEmbeddings

_embedding_model = None

def get_embedding_model():
    global _embedding_model

    if _embedding_model is None:
        _embedding_model = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

    return _embedding_model