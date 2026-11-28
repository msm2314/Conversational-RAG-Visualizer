from backend.pdf_processor import extract_pdf_text
from backend.text_chunker import split_documents
from backend.vector_store import create_vector_store


with open("data/sample.pdf", "rb") as pdf_file:

    documents = extract_pdf_text([pdf_file])

    chunks = split_documents(documents)


vector_store = create_vector_store(chunks)

print("Total pages:", len(documents))
print("Total chunks:", len(chunks))

print("Vectors stored:", vector_store.index.ntotal)

print("Vector dimensions:", vector_store.index.d)

print("Index type:", type(vector_store.index).__name__)

print("\nFAISS vector store created successfully!")
