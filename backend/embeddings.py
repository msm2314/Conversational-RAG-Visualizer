from langchain_google_genai import GoogleGenerativeAIEmbeddings

from config.settings import GOOGLE_API_KEY, EMBEDDING_MODEL


def get_embedding_model():

    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=GOOGLE_API_KEY
    )

    return embeddings
