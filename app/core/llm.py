"""
llm.py — Language Model Loader
────────────────────────────────
WHAT DOES THE LLM DO IN A RAG SYSTEM?
  The LLM (Large Language Model) is the "Answer Generator."
  It receives:
    - A system prompt (instructions)
    - Retrieved document chunks (the context)
    - The user's question
  And generates a natural language answer grounded in that context.

  WITHOUT RAG: LLM answers from training data → may hallucinate
  WITH RAG:    LLM answers from retrieved documents → grounded in facts

WHAT IS HALLUCINATION?
  When an LLM confidently states something false. It happens because
  LLMs are trained to predict plausible-sounding text, not to verify facts.
  RAG reduces hallucination by giving the model a "cheat sheet" (retrieved chunks)
  to base its answer on, rather than relying on memorized patterns.

PROVIDER OPTIONS:
  1. Ollama (local, free): runs models like Llama 3.2 on your own machine
  2. OpenAI/compatible: cloud APIs — costs money but more powerful
"""

import logging
from functools import lru_cache

from langchain_core.language_models import BaseLLM

from app.config import Config

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_llm() -> BaseLLM:
    """
    Load the LLM based on the LLM_PROVIDER setting in .env.

    Returns:
        A LangChain-compatible LLM object.
    """
    provider = Config.LLM_PROVIDER.lower()
    logger.info(f"Loading LLM provider: {provider}")

    if provider == "ollama":
        return _load_ollama()
    elif provider == "openai":
        return _load_openai()
    else:
        raise ValueError(
            f"Unknown LLM_PROVIDER: '{provider}'. "
            "Valid options: 'ollama', 'openai'"
        )


def _load_ollama():
    """
    Load an Ollama model (runs locally on your machine).

    Prerequisites:
        1. Install Ollama: https://ollama.com/download
        2. Pull a model: ollama pull llama3.2
        3. Ollama runs as a background service on port 11434
    """
    from langchain_ollama import OllamaLLM

    llm = OllamaLLM(
        model=Config.OLLAMA_MODEL,
        base_url=Config.OLLAMA_BASE_URL,
        temperature=0.1,   # Low temperature = more deterministic, less creative
                           # Good for Q&A where we want factual answers
    )
    logger.info(f"Ollama LLM loaded: {Config.OLLAMA_MODEL}")
    return llm


def _load_openai():
    """
    Load an OpenAI-compatible API (OpenAI, Groq, Together, Mistral, etc.).
    Any provider that exposes an OpenAI-compatible /v1/chat/completions endpoint works.
    """
    from langchain_openai import ChatOpenAI

    if not Config.OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY not set in .env file.")

    llm = ChatOpenAI(
        model=Config.OPENAI_MODEL,
        api_key=Config.OPENAI_API_KEY,
        base_url=Config.OPENAI_BASE_URL,
        temperature=0.1,
    )
    logger.info(f"OpenAI LLM loaded: {Config.OPENAI_MODEL}")
    return llm