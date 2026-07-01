"""
vector_store.py — Vector Database Interface
─────────────────────────────────────────────
Uses Milvus (via langchain-milvus) for storing and searching document
embeddings. Milvus Lite runs as an embedded local file (no separate
server needed) — set MILVUS_URI to a remote Milvus/Zilliz endpoint in
.env to scale up to a full server without changing this code.
"""

from langchain_milvus import Milvus
from app.core.embeddings import get_embedding_model
from app.config import Config

vector_store = None


def _get_store():
    global vector_store

    if vector_store is None:
        vector_store = Milvus(
            embedding_function=get_embedding_model(),
            collection_name=Config.MILVUS_COLLECTION,
            connection_args={"uri": Config.MILVUS_URI},
            auto_id=True,
        )

    return vector_store


def add_documents_to_store(documents):
    store = _get_store()
    store.add_documents(documents)
    return True


def search_documents(query, k=4):
    store = _get_store()
    return store.similarity_search_with_score(query, k=k)


def collection_exists_and_has_data():
    global vector_store
    return vector_store is not None
