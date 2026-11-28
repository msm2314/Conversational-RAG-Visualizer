from pdf_processor import extract_pdf_text
from text_chunker import split_documents
from vector_store import create_vector_store
from retriever import retrieve_documents
from llm import generate_answer, rewrite_question


def process_pdfs(pdf_files):

    if not pdf_files:
        raise ValueError("Please upload at least one PDF.")

    documents = extract_pdf_text(pdf_files)

    if not documents:
        raise ValueError("No readable text found in the PDFs.")

    chunks = split_documents(documents)

    vector_store = create_vector_store(chunks)

    return vector_store


def ask_question(
    vector_store,
    question,
    chat_history=None
):

    if vector_store is None:
        raise ValueError("Please process the PDFs first.")

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if chat_history is None:
        chat_history = []

    standalone_question = rewrite_question(
        question,
        chat_history
    )

    relevant_documents = retrieve_documents(
        vector_store,
        standalone_question
    )

    answer = generate_answer(
        standalone_question,
        relevant_documents
    )

    return answer, relevant_documents
