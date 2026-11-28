
from contextlib import nullcontext

from langchain_community.vectorstores import FAISS

from backend.embeddings import get_embedding_model


def create_vector_store(chunks, tracker=None):

    if not chunks:
        raise ValueError("No text chunks available to index.")

    embeddings = get_embedding_model()

    texts = [
        chunk.page_content
        for chunk in chunks
    ]

    metadatas = [
        chunk.metadata
        for chunk in chunks
    ]

    # Stage 1: Generate document embeddings
    with (
        tracker.stage("Gemini Document Embeddings")
        if tracker else nullcontext({})
    ) as output:

        vectors = embeddings.embed_documents(texts)

        output["vector_count"] = len(vectors)
        output["dimensions"] = len(vectors[0])

        output["vectors"] = [
            {
                "chunk_id": index + 1,
                "source": chunk.metadata["source"],
                "page": chunk.metadata["page"],
                "vector": vector
            }
            for index, (chunk, vector) in enumerate(
                zip(chunks, vectors)
            )
        ]

    # Stage 2: Create the FAISS index
    with (
        tracker.stage("FAISS Vector Index")
        if tracker else nullcontext({})
    ) as output:

        text_embeddings = list(zip(texts, vectors))

        vector_store = FAISS.from_embeddings(
            text_embeddings=text_embeddings,
            embedding=embeddings,
            metadatas=metadatas
        )

        output["index_type"] = type(
            vector_store.index
        ).__name__

        output["total_vectors"] = (
            vector_store.index.ntotal
        )

        output["dimensions"] = vector_store.index.d

        output["document_mapping"] = [
            {
                "index": int(index),
                "document_id": document_id,
                "source": metadatas[index]["source"],
                "page": metadatas[index]["page"]
            }
            for index, document_id in
            vector_store.index_to_docstore_id.items()
        ]

    return vector_store

