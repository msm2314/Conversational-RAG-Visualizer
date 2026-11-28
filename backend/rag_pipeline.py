
from backend.pdf_processor import extract_pdf_text
from backend.text_chunker import split_documents
from backend.vector_store import create_vector_store
from backend.retriever import retrieve_documents
from backend.llm import generate_answer, rewrite_question

from utils.pipeline_tracker import PipelineTracker

from config.settings import CHUNK_SIZE, CHUNK_OVERLAP


def process_pdfs(pdf_files, tracker=None):

    if tracker is None:
        tracker = PipelineTracker()

    # Stage 1: PDF upload
    with tracker.stage("PDF Upload") as output:

        if not pdf_files:
            raise ValueError(
                "Please upload at least one PDF."
            )

        output["file_count"] = len(pdf_files)

        output["files"] = [
            {
                "filename": pdf_file.name,
                "size_bytes": getattr(
                    pdf_file, "size", None
                )
            }
            for pdf_file in pdf_files
        ]

        for pdf_file in pdf_files:
            pdf_file.seek(0)

    # Stage 2: PDF text extraction
    with tracker.stage("PDF Text Extraction") as output:

        documents = extract_pdf_text(pdf_files)

        if not documents:
            raise ValueError(
                "No readable text found in the PDFs."
            )

        output["page_count"] = len(documents)

        output["total_characters"] = sum(
            len(document.page_content)
            for document in documents
        )

        output["pages"] = [
            {
                "source": document.metadata["source"],
                "page": document.metadata["page"],
                "characters": len(document.page_content),
                "text": document.page_content
            }
            for document in documents
        ]

    # Stage 3: Text chunking
    with tracker.stage("Recursive Text Chunking") as output:

        chunks = split_documents(documents)

        output["chunk_size"] = CHUNK_SIZE
        output["chunk_overlap"] = CHUNK_OVERLAP
        output["chunk_count"] = len(chunks)

        output["chunks"] = [
            {
                "chunk_id": index,
                "source": chunk.metadata["source"],
                "page": chunk.metadata["page"],
                "characters": len(chunk.page_content),
                "text": chunk.page_content
            }
            for index, chunk in enumerate(
                chunks, start=1
            )
        ]

    # Stages 4 and 5: Embeddings and FAISS
    vector_store = create_vector_store(
        chunks,
        tracker=tracker
    )

    return vector_store


def ask_question(
    vector_store,
    question,
    chat_history=None,
    tracker=None
):

    if tracker is None:
        tracker = PipelineTracker()

    with tracker.stage("User Question") as output:

        if vector_store is None:
            raise ValueError(
                "Please process the PDFs first."
            )

        if not question.strip():
            raise ValueError(
                "Question cannot be empty."
            )

        output["question"] = question

    if chat_history is None:
        chat_history = []

    # Question rewriting
    standalone_question = rewrite_question(
        question,
        chat_history,
        tracker=tracker
    )

    # Query embedding and similarity search
    relevant_documents = retrieve_documents(
        vector_store,
        standalone_question,
        tracker=tracker
    )

    # Prompt, generation and citation validation
    answer = generate_answer(
        standalone_question,
        relevant_documents,
        tracker=tracker
    )

    with tracker.stage("Final Answer") as output:

        output["question"] = question
        output["rewritten_question"] = standalone_question
        output["answer"] = answer

        output["retrieved_source_count"] = len(
            relevant_documents
        )

    return answer, relevant_documents

