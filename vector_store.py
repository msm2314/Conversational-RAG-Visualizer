from langchain_community.vectorstores import FAISS

from embeddings import get_embedding_model


def create_vector_store(chunks):

    if not chunks:
        raise ValueError("No text chunks available to index.")

    embeddings = get_embedding_model()

    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    return vector_store
