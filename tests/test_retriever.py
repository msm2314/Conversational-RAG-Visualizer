from backend.pdf_processor import extract_pdf_text
from backend.text_chunker import split_documents
from backend.vector_store import create_vector_store
from backend.retriever import retrieve_documents


with open("data/sample.pdf", "rb") as pdf_file:

    documents = extract_pdf_text([pdf_file])

    chunks = split_documents(documents)


vector_store = create_vector_store(chunks)

print("Vector store created successfully!")


while True:

    question = input("\nEnter your question: ")

    if question.lower().strip() == "exit":
        break

    if not question.strip():
        continue

    results = retrieve_documents(
        vector_store,
        question
    )

    print("\nRetrieved documents:", len(results))

    for index, document in enumerate(
        results, start=1
    ):

        print("\n" + "=" * 50)

        print("Rank:", index)

        print("Source:", document.metadata["source"])

        print("Page:", document.metadata["page"])

        print("Content:")

        print(document.page_content)
