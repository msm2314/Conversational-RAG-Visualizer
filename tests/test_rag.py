from backend.rag_pipeline import process_pdfs, ask_question


with open("data/sample.pdf", "rb") as pdf_file:

    vector_store = process_pdfs([pdf_file])


print("RAG chatbot is ready!")
print("Type 'exit' to stop.")


while True:

    question = input("\nEnter your question: ")

    if question.strip().lower() == "exit":
        break

    if not question.strip():
        continue

    try:

        answer, sources = ask_question(
            vector_store,
            question
        )

        print("\nAnswer:")
        print(answer)

        print("\nRetrieved Sources:")

        for document in sources:

            print(
                document.metadata["source"],
                "- Page",
                document.metadata["page"]
            )

    except Exception as error:

        print("Error:", error)
