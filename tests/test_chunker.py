from backend.pdf_processor import extract_pdf_text
from backend.text_chunker import split_documents


with open("data/sample.pdf", "rb") as pdf_file:

    documents = extract_pdf_text([pdf_file])

    chunks = split_documents(documents)

    print("Total pages:", len(documents))
    print("Total chunks:", len(chunks))

    for index, chunk in enumerate(chunks, start=1):

        print("\n" + "=" * 50)

        print("Chunk:", index)
        print("Source:", chunk.metadata["source"])
        print("Page:", chunk.metadata["page"])
        print("Length:", len(chunk.page_content))

        print("Content:")
        print(chunk.page_content)
