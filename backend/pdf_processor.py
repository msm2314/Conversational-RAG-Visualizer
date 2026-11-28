from pypdf import PdfReader
from langchain_core.documents import Document


def extract_pdf_text(pdf_files):
    documents = []

    for pdf_file in pdf_files:

        reader = PdfReader(pdf_file)

        for page_number, page in enumerate(
            reader.pages, start=1
        ):

            text = page.extract_text()

            if text and text.strip():

                document = Document(
                    page_content=text.strip(),
                    metadata={
                        "source": pdf_file.name,
                        "page": page_number
                    }
                )

                documents.append(document)

    return documents
