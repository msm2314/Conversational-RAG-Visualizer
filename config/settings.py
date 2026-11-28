import os
from pathlib import Path
from dotenv import load_dotenv


# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables
load_dotenv(BASE_DIR / ".env")

# Gemini API configuration
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY is missing from .env")


# AI models
GEMINI_MODEL = "gemini-flash-lite-latest"
EMBEDDING_MODEL = "models/gemini-embedding-2"


# Text chunking configuration
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


# Retrieval configuration
TOP_K = 4
