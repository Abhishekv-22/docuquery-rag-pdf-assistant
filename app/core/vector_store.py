from langchain_community.vectorstores import FAISS
from app.core.embeddings import get_embedding_model

vector_store = None

def add_documents_to_store(documents):
    global vector_store

    embeddings = get_embedding_model()

    if vector_store is None:
        vector_store = FAISS.from_documents(documents, embeddings)
    else:
        vector_store.add_documents(documents)

    return True


def search_documents(query, k=4):
    global vector_store

    if vector_store is None:
        return []

    return vector_store.similarity_search_with_score(query, k=k)


def collection_exists_and_has_data():
    global vector_store
    return vector_store is not None