from backend.pdf_processor import extract_pdf_text
from backend.text_chunker import split_documents
from backend.embeddings import get_embedding_model


with open("data/sample.pdf", "rb") as pdf_file:

    documents = extract_pdf_text([pdf_file])

    chunks = split_documents(documents)


embedding_model = get_embedding_model()

texts = [chunk.page_content for chunk in chunks]

vectors = embedding_model.embed_documents(texts)

print("Total chunks:", len(chunks))
print("Total vectors:", len(vectors))

for index, vector in enumerate(vectors, start=1):

    print("\n" + "=" * 50)

    print("Chunk:", index)
    print("Vector dimensions:", len(vector))
    print("First 10 values:", vector[:10])


query = "Who developed Java?"

query_vector = embedding_model.embed_query(query)

print("\n" + "=" * 50)

print("Query:", query)
print("Query vector dimensions:", len(query_vector))
print("First 10 values:", query_vector[:10])
