
from contextlib import nullcontext

from config.settings import TOP_K


def retrieve_documents(
    vector_store,
    question,
    tracker=None
):

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    # Stage 1: Generate the query embedding
    with (
        tracker.stage(
            "Query Embedding",
            {"question": question}
        )
        if tracker else nullcontext({})
    ) as output:

        query_vector = (
            vector_store.embedding_function.embed_query(
                question
            )
        )

        output["question"] = question
        output["dimensions"] = len(query_vector)
        output["query_vector"] = query_vector

    # Stage 2: Search FAISS
    with (
        tracker.stage("FAISS Similarity Search")
        if tracker else nullcontext({})
    ) as output:

        results = (
            vector_store.similarity_search_with_score_by_vector(
                query_vector,
                k=TOP_K
            )
        )

        relevant_documents = [
            document
            for document, score in results
        ]

        output["top_k"] = TOP_K

        output["retrieved_count"] = len(results)

        output["results"] = [
            {
                "rank": index,
                "source": document.metadata["source"],
                "page": document.metadata["page"],
                "score": float(score),
                "text": document.page_content
            }
            for index, (document, score) in enumerate(
                results, start=1
            )
        ]

    return relevant_documents


def retrieve_with_scores(vector_store, question):

    return vector_store.similarity_search_with_score(
        question,
        k=TOP_K
    )

