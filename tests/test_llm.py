from backend.pdf_processor import extract_pdf_text
from backend.text_chunker import split_documents
from backend.vector_store import create_vector_store
from backend.retriever import retrieve_documents
from backend.llm import generate_answer


with open("data/sample.pdf", "rb") as pdf_file:

    documents = extract_pdf_text([pdf_file])

    chunks = split_documents(documents)


vector_store = create_vector_store(chunks)

print("PDF indexed successfully!")
print("Type 'exit' to stop.")


while True:

    question = input("\nEnter your question: ")

    if question.strip().lower() == "exit":
        break

    if not question.strip():
        continue

    relevant_documents = retrieve_documents(
        vector_store,
        question
    )

    answer = generate_answer(
        question,
        relevant_documents
    )

    print("\nAnswer:")
    print(answer)
