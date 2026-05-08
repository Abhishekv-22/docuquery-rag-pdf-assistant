"""
rag_pipeline.py — The RAG Retrieval & Answer Generation Pipeline
──────────────────────────────────────────────────────────────────
THIS IS THE HEART OF THE PROJECT.

RAG (Retrieval-Augmented Generation) Pipeline Steps:
  1. USER asks: "What is the refund policy?"
  2. EMBED query → query vector [0.12, -0.45, ...]
  3. RETRIEVE top-K similar chunks from Milvus
  4. BUILD prompt = system instructions + retrieved chunks + user question
  5. GENERATE answer using the LLM
  6. RETURN answer + source citations

WHY LANGCHAIN?
  LangChain provides ready-made "chain" components so we don't
  have to wire up embeddings → vector store → LLM → prompt manually.
  It handles the boilerplate while staying transparent enough to understand.

  LCEL (LangChain Expression Language):
    chain = retriever | prompt | llm | output_parser
    This pipe (|) syntax creates a processing pipeline where each step's
    output becomes the next step's input. It's like Unix pipes for AI!
"""

import logging
from typing import Dict, Any, List

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document

from app.core.vector_store import search_documents
from app.core.llm import get_llm
from app.config import Config

logger = logging.getLogger(__name__)


# ── System Prompt Template ─────────────────────────────────────────────────────
# {context} and {question} are placeholders filled in at runtime.
# The prompt instructs the LLM to ONLY use the provided context —
# this is the primary mechanism for reducing hallucinations.

RAG_PROMPT_TEMPLATE = """You are a helpful document assistant. Your job is to answer questions \
based ONLY on the provided document context below.

Rules:
- If the answer is clearly in the context, answer it directly and concisely.
- If the context doesn't contain enough information, say: "I don't have enough information in the provided documents to answer that."
- Do NOT make up information that isn't in the context.
- Cite which part of the document supports your answer when possible.

─────────────────────────────
DOCUMENT CONTEXT:
{context}
─────────────────────────────

USER QUESTION: {question}

ANSWER:"""

RAG_PROMPT = PromptTemplate(
    template=RAG_PROMPT_TEMPLATE,
    input_variables=["context", "question"],
)


def format_docs(docs: List[Document]) -> str:
    """
    Convert a list of Documents into a single string for the prompt.

    Each chunk is separated by a divider and labeled with its source.
    This makes it easy for the LLM to understand where information comes from.

    Args:
        docs: List of retrieved Document objects.

    Returns:
        Formatted string of all chunk contents.
    """
    formatted = []
    for i, doc in enumerate(docs):
        source = doc.metadata.get("source", "unknown")
        chunk_idx = doc.metadata.get("chunk_index", i)
        formatted.append(
            f"[Chunk {chunk_idx} | Source: {source}]\n{doc.page_content}"
        )
    return "\n\n---\n\n".join(formatted)


#def build_rag_chain():
    """
    Build the full RAG chain using LangChain Expression Language (LCEL).

    Chain structure:
      Input: {"question": "..."}
        │
        ├─→ retriever   → fetches relevant Document chunks from Milvus
        │                 (runs in parallel with passing question through)
        │
        ├─→ prompt      → formats chunks + question into the prompt template
        │
        ├─→ llm         → generates the answer
        │
        └─→ StrOutputParser → extracts plain text from the LLM response object

    Returns:
        A runnable LangChain chain.
    """
    retriever = get_retriever(top_k=Config.TOP_K_RESULTS)
    llm = get_llm()

    # LCEL chain — reads like a recipe:
    chain = (
        {
            # Run retriever on the question, then format the docs
            "context": retriever | format_docs,
            # Pass the question straight through unchanged
            "question": RunnablePassthrough(),
        }
        | RAG_PROMPT       # fill in the prompt template
        | llm              # generate the answer
        | StrOutputParser()  # convert LLM output object → plain string
    )

    return chain


def ask_question(question: str) -> Dict[str, Any]:
    """
    Main entry point: ask a question and get back an answer + sources.
    """

    logger.info(f"Processing question: '{question}'")

    # Retrieve relevant chunks using FAISS
    retrieved_chunks = search_documents(
        query=question,
        k=Config.TOP_K_RESULTS
    )

    if not retrieved_chunks:
        return {
            "answer": "No relevant documents found. Please upload a PDF first.",
            "sources": [],
            "question": question,
        }

    # Simple answer generation from retrieved chunks
    try:
        answer_parts = []

        for doc, score in retrieved_chunks:
            answer_parts.append(doc.page_content)

        answer = f"""
Based on the retrieved document context:

{answer_parts[0][:1200]}
"""

    except Exception as e:
        logger.error(f"Answer generation failed: {e}")
        answer = f"Error generating answer: {str(e)}"

    return {
        "answer": answer,
        "sources": retrieved_chunks,
        "question": question,
    }