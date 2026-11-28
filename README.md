# Conversational RAG Visualizer

An intelligent document question-answering application built using
Retrieval-Augmented Generation (RAG), Google Gemini, LangChain,
FAISS and Streamlit.

The application allows users to upload multiple PDF documents
and interact with their content through natural language questions.

**Inspect every stage of a real PDF question-answering pipeline, from extracted text and embeddings to FAISS retrieval and Gemini responses.**

Base implementation: [Pdf-ChatBot](https://github.com/msm2314/Pdf-ChatBot).

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white) ![Gemini](https://img.shields.io/badge/Google-Gemini-4285F4) ![FAISS](https://img.shields.io/badge/Vector_Search-FAISS-555555)

## Features

- Multiple PDF document uploads
- Automated PDF text extraction
- Recursive text chunking with overlap
- Gemini-powered vector embeddings
- FAISS vector indexing and similarity search
- Document-grounded answer generation
- Conversational question rewriting
- Context-aware follow-up questions
- Source citation identifier validation
- Filename and page number references
- Expandable retrieved source excerpts
- Interactive Streamlit chat interface
- Session-based conversation memory
- Environment-based API key management

## Interactive pipeline visualizer

Open the **RAG Visualizer** page after processing a PDF or asking a question. Four tabs expose actual session data:

| Tab | What you can inspect |
|---|---|
| Pipeline Flow | Stage order, completion status and errors |
| Document Processing | Extracted pages, chunk text and lengths, actual embedding values, FAISS index and document mappings |
| Question Answering | Original and rewritten questions, query vector, ranked squared L2 distances, formatted prompts, raw Gemini response and citation mapping |
| Performance | Recorded stage durations and generation token metadata when available |

The visualizer reuses recorded data; viewing it does not make additional Gemini requests. It displays the latest question trace and current indexing trace, not live animation or hidden model reasoning.

![RAG architecture diagram](assets/architecture.png)

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| Google Gemini | Answer generation |
| Gemini Embeddings | Vector generation |
| LangChain | RAG orchestration |
| FAISS | Vector indexing and retrieval |
| PyPDF | PDF text extraction |
| Streamlit | Web interface |
| Python-dotenv | Environment configuration |
| pandas | Visualization data tables and charts |

## System Architecture

### Document Indexing Pipeline

```mermaid
flowchart TD
    A[Upload PDF Documents] --> B[PDF Text Extraction]
    B --> C[Recursive Text Chunking]
    C --> D[Gemini Embeddings]
    D --> E[FAISS Vector Store]
```

### Question Answering Pipeline

```mermaid
flowchart TD
    A[User Question] --> B[Question Rewriting]
    H[Conversation History] --> B
    B --> C[Query Embedding]
    C --> D[FAISS Similarity Search]
    E[FAISS Vector Store] --> D
    D --> F[Relevant Document Chunks]
    F --> G[Prompt Construction]
    B --> G
    G --> I[Gemini LLM]
    I --> J[Citation Validation]
    J --> K[Final Answer]
```

## Project Structure

```text
Conversational-RAG-Visualizer/
├── app.py
├── backend/          # Extraction, chunking, embeddings, retrieval, LLM, pipeline
├── config/           # settings.py
├── utils/            # pipeline_tracker.py
├── pages/            # 1_RAG_Visualizer.py
├── tests/            # Manual module and integration scripts
├── data/             # sample.pdf
├── assets/           # architecture.png
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Module Responsibilities

| File | Responsibility |
|---|---|
| app.py | Streamlit frontend |
| config/settings.py | Centralized configuration |
| backend/pdf_processor.py | PDF text and metadata extraction |
| backend/text_chunker.py | Recursive document splitting |
| backend/embeddings.py | Gemini embedding integration |
| backend/vector_store.py | FAISS vector indexing |
| backend/retriever.py | Semantic similarity search |
| backend/llm.py | Answer generation, question rewriting and citations |
| backend/rag_pipeline.py | Backend workflow orchestration |

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/msm2314/Conversational-RAG-Visualizer.git
cd Conversational-RAG-Visualizer
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
```

### 3. Activate the virtual environment

Linux/macOS:

```bash
source venv/bin/activate
```

Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure the Gemini API key

Generate an API key from Google AI Studio:

https://aistudio.google.com/apikey

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_api_key_here
```

Never commit the actual API key to GitHub.

### 6. Run the application

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

## Usage

1. Launch the Streamlit application.
2. Upload one or more PDF documents.
3. Click Process PDFs.
4. Wait for document indexing to complete.
5. Ask questions about the uploaded documents.
6. View generated answers and retrieved source excerpts.
7. Ask contextual follow-up questions.
8. Open the RAG Visualizer from the sidebar to inspect the execution trace.

## Configuration

The configuration parameters are defined in `config/settings.py`.

| Parameter | Value |
|---|---|
| Generation Model | gemini-flash-lite-latest |
| Embedding Model | models/gemini-embedding-2 |
| Chunk Size | 1000 characters |
| Chunk Overlap | 200 characters |
| Top-K Retrieval | 4 |
| Temperature | 0.2 |

Model availability depends on Google Gemini API access.

## Example Conversation

User: Who developed Java?

Assistant: Java was developed by James Gosling and his team
at Sun Microsystems. [sample.pdf, Page 1]

User: When was it released?

Assistant: Java was first released in 1995.
[sample.pdf, Page 1]

## Testing

From the project root, with the virtual environment activated:

```bash
python -m tests.test_pdf
python -m tests.test_gemini
python -m tests.test_rag
```

The sample document is in `data/sample.pdf`. Gemini tests require an API key and consume quota.

## Limitations

- Traces retain document text and vectors in memory, which increases memory use for large PDFs.

- Requires an internet connection and a Gemini API key. Document text and questions are sent to Google for embeddings and generation; avoid uploading sensitive documents without appropriate authorization.
- Subject to Gemini API quotas and pricing.
- Scanned PDFs require OCR before text extraction.
- FAISS indexes are stored in memory.
- Conversation history is session-based.
- Citation validation checks source identifiers but does
  not guarantee factual entailment.
- Retrieval quality depends on document content and
  embedding quality.

## Future Enhancements

- Ollama integration for local LLM execution
- Persistent FAISS indexes
- OCR support for scanned documents
- Hybrid keyword and semantic search
- Document reranking
- Automated evaluation of retrieval quality
- Chat history export
- Docker-based deployment
- User authentication

## Author

Shreyas Mahajan

GitHub: https://github.com/msm2314

## Acknowledgements

- Google Gemini
- LangChain
- FAISS
- Streamlit
- PyPDF

