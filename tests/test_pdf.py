from backend.pdf_processor import extract_pdf_text

with open("data/sample.pdf", "rb") as pdf_file:

    documents = extract_pdf_text([pdf_file])

    print("Total extracted pages:", len(documents))

    for document in documents:

        print("\n" + "=" * 50)

        print("Source:", document.metadata["source"])

        print("Page:", document.metadata["page"])

        print("Content:")

        print(document.page_content)
