from config import TOP_K


def retrieve_documents(vector_store, question):

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    relevant_documents = vector_store.similarity_search(
        question,
        k=TOP_K
    )

    return relevant_documents
