import streamlit as st

from rag_pipeline import process_pdfs, ask_question


# Page configuration
st.set_page_config(
    page_title="AI PDF Chatbot",
    page_icon="📚",
    layout="wide"
)


# Initialize session state
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "messages" not in st.session_state:
    st.session_state.messages = []


# Application title
st.title("📚 AI-Powered PDF Chatbot")

st.caption(
    "Powered by Gemini, LangChain, FAISS and Streamlit"
)


# Function to display retrieved sources
def display_sources(sources):

    with st.expander("View retrieved sources"):

        for index, document in enumerate(
            sources, start=1
        ):

            source = document.metadata["source"]
            page = document.metadata["page"]

            st.markdown(
                f"**Source {index}: {source} | Page {page}**"
            )

            st.text(document.page_content)

            st.divider()


# Sidebar
with st.sidebar:

    st.header("PDF Documents")

    uploaded_files = st.file_uploader(
        "Upload your PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button("Process PDFs", use_container_width=True):

        if not uploaded_files:

            st.warning("Please upload at least one PDF.")

        else:

            # Reset previous documents and chat
            st.session_state.vector_store = None
            st.session_state.messages = []

            try:

                with st.spinner("Processing your PDFs..."):

                    st.session_state.vector_store = (
                        process_pdfs(uploaded_files)
                    )

                st.success("PDFs indexed successfully!")

            except Exception as error:

                st.error(f"Processing failed: {error}")

    st.divider()

    if st.session_state.vector_store is not None:

        st.success("Vector store is ready.")

        st.write(
            "Indexed chunks:",
            st.session_state.vector_store.index.ntotal
        )

    if st.button("Clear Chat", use_container_width=True):

        st.session_state.messages = []

        st.rerun()

    st.divider()

    st.caption("AI-Powered PDF Chatbot using RAG")


# Display previous chat messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):

            display_sources(message["sources"])


# Chat input
question = st.chat_input(
    "Ask a question about your PDFs...",
    disabled=st.session_state.vector_store is None
)


# Handle user question
if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.markdown(question)

    with st.chat_message("assistant"):

        try:

            with st.spinner("Generating answer..."):

                answer, sources = ask_question(
                    st.session_state.vector_store,
                    question
                )

            st.markdown(answer)

            display_sources(sources)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources
            })

        except Exception as error:

            st.error(f"Unable to generate answer: {error}")


# Initial instructions
if st.session_state.vector_store is None:

    st.info(
        "Upload PDF documents using the sidebar "
        "and click Process PDFs to start chatting."
    )
