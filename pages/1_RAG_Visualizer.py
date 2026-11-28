
import streamlit as st
import pandas as pd


st.set_page_config(
    page_title="RAG Pipeline Visualizer",
    page_icon="📊",
    layout="wide"
)


st.title("📊 RAG Pipeline Visualizer")

st.caption(
    "Inspect the actual execution of the "
    "Retrieval-Augmented Generation pipeline."
)

st.page_link(
    "app.py",
    label="Back to PDF Chatbot",
    icon="💬"
)


# Read trackers shared by app.py
indexing_tracker = st.session_state.get(
    "indexing_tracker"
)

question_tracker = st.session_state.get(
    "question_tracker"
)

indexing_steps = (
    indexing_tracker.steps
    if indexing_tracker else []
)

question_steps = (
    question_tracker.steps
    if question_tracker else []
)


# Utility: Find a specific processing stage
def find_stage(steps, name):

    for step in steps:

        if step["name"] == name:

            return step["outputs"]

    return {}


# Utility: Display vector dimensions
def display_vector(vector, key):

    if not vector:

        st.info("No vector available.")
        return

    st.metric("Vector Dimensions", len(vector))

    count = st.slider(
        "Number of dimensions to visualize",
        min_value=1,
        max_value=len(vector),
        value=min(50, len(vector)),
        key=f"slider_{key}"
    )

    vector_df = pd.DataFrame({
        "Dimension": range(count),
        "Value": vector[:count]
    })

    st.bar_chart(
        vector_df,
        x="Dimension",
        y="Value"
    )

    st.caption(
        "Each bar represents the actual value "
        "of one embedding dimension."
    )

    with st.expander("View complete numerical vector"):

        st.json(vector)


# Utility: Display pipeline flow
def display_flow(steps):

    if not steps:

        st.info("No execution data available.")
        return

    for index, step in enumerate(steps, start=1):

        status = step["status"]

        icon = {
            "Completed": "✅",
            "Failed": "❌",
            "Running": "⏳"
        }.get(status, "⚪")

        with st.container(border=True):

            col1, col2 = st.columns([4, 1])

            with col1:

                st.markdown(
                    f"**{icon} Stage {index}: "
                    f"{step['name']}**"
                )

                st.caption(status)

            with col2:

                st.metric(
                    "Time",
                    f"{step['duration_ms']} ms"
                )

            if step["error"]:

                st.error(step["error"])

        if index != len(steps):

            st.markdown("⬇️")


# Utility: Display timing chart
def display_timings(steps):

    if not steps:
        return

    timing_df = pd.DataFrame([
        {
            "Stage": step["name"],
            "Time (ms)": step["duration_ms"],
            "Status": step["status"]
        }
        for step in steps
    ])

    st.metric(
        "Total Recorded Execution Time",
        f"{timing_df['Time (ms)'].sum() / 1000:.3f} s"
    )

    st.bar_chart(
        timing_df,
        x="Stage",
        y="Time (ms)",
        horizontal=True
    )

    st.dataframe(
        timing_df,
        use_container_width=True,
        hide_index=True
    )


# Extract metrics from indexing stages
extraction = find_stage(
    indexing_steps,
    "PDF Text Extraction"
)

chunking = find_stage(
    indexing_steps,
    "Recursive Text Chunking"
)

embedding = find_stage(
    indexing_steps,
    "Gemini Document Embeddings"
)

faiss_data = find_stage(
    indexing_steps,
    "FAISS Vector Index"
)


# Dashboard summary
col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Extracted Pages",
    extraction.get("page_count", 0)
)

col2.metric(
    "Text Chunks",
    chunking.get("chunk_count", 0)
)

col3.metric(
    "Vector Dimensions",
    embedding.get("dimensions", 0)
)

col4.metric(
    "Indexed Vectors",
    faiss_data.get("total_vectors", 0)
)


st.divider()


# Main visualization tabs
overview_tab, indexing_tab, question_tab, time_tab = (
    st.tabs([
        "🔄 Pipeline Flow",
        "📄 Document Processing",
        "🤖 Question Answering",
        "⏱️ Performance"
    ])
)


# ==========================================
# TAB 1: COMPLETE PIPELINE FLOW
# ==========================================

with overview_tab:

    st.header("Complete Execution Flow")

    left, right = st.columns(2)

    with left:

        st.subheader("Document Indexing")

        st.caption(
            "Executed when you click Process PDFs."
        )

        display_flow(indexing_steps)

    with right:

        st.subheader("Question Answering")

        st.caption(
            "Executed when you ask a question."
        )

        display_flow(question_steps)


# ==========================================
# TAB 2: DOCUMENT PROCESSING
# ==========================================

with indexing_tab:

    if not indexing_steps:

        st.info(
            "Upload and process a PDF on the "
            "chatbot page first."
        )

    else:

        # PDF upload
        st.header("1. PDF Upload")

        upload_data = find_stage(
            indexing_steps,
            "PDF Upload"
        )

        st.metric(
            "Uploaded Files",
            upload_data.get("file_count", 0)
        )

        if upload_data.get("files"):

            st.dataframe(
                upload_data["files"],
                hide_index=True
            )

        st.divider()

        # Text extraction
        st.header("2. PDF Text Extraction")

        st.metric(
            "Extracted Characters",
            extraction.get("total_characters", 0)
        )

        for page in extraction.get("pages", []):

            label = (
                f"{page['source']} — Page {page['page']}"
                f" ({page['characters']} characters)"
            )

            with st.expander(label):

                st.text(page["text"])

        st.divider()

        # Text chunking
        st.header("3. Recursive Text Chunking")

        a, b, c = st.columns(3)

        a.metric(
            "Chunk Size",
            chunking.get("chunk_size", 0)
        )

        b.metric(
            "Chunk Overlap",
            chunking.get("chunk_overlap", 0)
        )

        c.metric(
            "Generated Chunks",
            chunking.get("chunk_count", 0)
        )

        chunks = chunking.get("chunks", [])

        if chunks:

            chunk_df = pd.DataFrame([
                {
                    "Chunk": f"C{chunk['chunk_id']}",
                    "Characters": chunk["characters"]
                }
                for chunk in chunks
            ])

            st.bar_chart(
                chunk_df,
                x="Chunk",
                y="Characters"
            )

            for chunk in chunks:

                with st.expander(
                    f"Chunk {chunk['chunk_id']} — "
                    f"Page {chunk['page']} — "
                    f"{chunk['characters']} characters"
                ):

                    st.write("Source:", chunk["source"])

                    st.text(chunk["text"])

        st.divider()

        # Document embeddings
        st.header("4. Gemini Vector Embeddings")

        vectors = embedding.get("vectors", [])

        if vectors:

            selected = st.selectbox(
                "Select a document chunk",
                range(len(vectors)),
                format_func=lambda index: (
                    f"Chunk {vectors[index]['chunk_id']} "
                    f"— Page {vectors[index]['page']}"
                )
            )

            selected_vector = vectors[selected]

            st.subheader("Original Chunk")

            st.text(
                chunks[selected]["text"]
            )

            st.subheader("Numerical Representation")

            display_vector(
                selected_vector["vector"],
                "document_vector"
            )

        st.divider()

        # FAISS vector database
        st.header("5. FAISS Vector Index")

        a, b, c = st.columns(3)

        a.metric(
            "Index Type",
            faiss_data.get("index_type", "N/A")
        )

        b.metric(
            "Total Vectors",
            faiss_data.get("total_vectors", 0)
        )

        c.metric(
            "Dimensions",
            faiss_data.get("dimensions", 0)
        )

        st.subheader("Vector to Document Mapping")

        if faiss_data.get("document_mapping"):

            st.dataframe(
                faiss_data["document_mapping"],
                use_container_width=True,
                hide_index=True
            )

        st.info(
            "FAISS stores the numerical vectors. "
            "LangChain maintains the mapping between "
            "vectors and their original document chunks."
        )


# ==========================================
# TAB 3: QUESTION ANSWERING
# ==========================================

with question_tab:

    if not question_steps:

        st.info(
            "Ask a question in the chatbot "
            "to visualize the retrieval process."
        )

    else:

        # Original question
        st.header("1. User Question")

        question_data = find_stage(
            question_steps,
            "User Question"
        )

        st.info(
            question_data.get("question", "")
        )

        st.divider()

        # Conversational rewriting
        st.header("2. Conversational Question Rewriting")

        rewrite_data = find_stage(
            question_steps,
            "Conversational Question Rewriting"
        )

        a, b = st.columns(2)

        with a:

            st.subheader("Original Question")

            st.write(
                rewrite_data.get("original_question", "")
            )

        with b:

            st.subheader("Standalone Question")

            st.write(
                rewrite_data.get("rewritten_question", "")
            )

        if rewrite_data.get("api_called"):

            with st.expander("Conversation History"):

                st.text(
                    rewrite_data.get("history", "")
                )

            with st.expander("Question Rewriting Prompt"):

                st.json(
                    rewrite_data.get("messages", [])
                )

        elif rewrite_data:

            st.caption(
                rewrite_data.get(
                    "reason",
                    "No rewriting request made."
                )
            )

        st.divider()

        # Query embedding
        st.header("3. Query Embedding")

        query_data = find_stage(
            question_steps,
            "Query Embedding"
        )

        if query_data.get("query_vector"):

            display_vector(
                query_data["query_vector"],
                "query_vector"
            )

        st.divider()

        # Semantic retrieval
        st.header("4. FAISS Similarity Search")

        retrieval = find_stage(
            question_steps,
            "FAISS Similarity Search"
        )

        a, b = st.columns(2)

        a.metric(
            "Requested Top-K",
            retrieval.get("top_k", 0)
        )

        b.metric(
            "Retrieved Chunks",
            retrieval.get("retrieved_count", 0)
        )

        results = retrieval.get("results", [])

        if results:

            scores_df = pd.DataFrame([
                {
                    "Result": (
                        f"Rank {result['rank']} "
                        f"— Page {result['page']}"
                    ),
                    "L2 Distance": result["score"]
                }
                for result in results
            ])

            st.bar_chart(
                scores_df,
                x="Result",
                y="L2 Distance"
            )

            st.caption(
                "Lower squared L2 distance indicates "
                "a closer vector match. It is not a "
                "confidence percentage."
            )

            for result in results:

                with st.expander(
                    f"Rank {result['rank']} | "
                    f"Page {result['page']} | "
                    f"Distance: {result['score']:.6f}"
                ):

                    st.write(
                        "Source:",
                        result["source"]
                    )

                    st.text(result["text"])

        st.divider()

        # Context and prompt
        st.header("5. Prompt Construction")

        prompt_data = find_stage(
            question_steps,
            "Prompt Construction"
        )

        st.metric(
            "Context Characters",
            prompt_data.get("context_characters", 0)
        )

        with st.expander(
            "Retrieved Context",
            expanded=True
        ):

            st.text(
                prompt_data.get("context", "")
            )

        for message in prompt_data.get("messages", []):

            with st.expander(
                f"{message['role'].upper()} PROMPT"
            ):

                st.text(message["content"])

        st.divider()

        # Gemini response
        st.header("6. Gemini Answer Generation")

        generation = find_stage(
            question_steps,
            "Gemini Answer Generation"
        )

        st.write(
            "Model:",
            generation.get("model", "N/A")
        )

        st.subheader("Raw Gemini Response")

        st.markdown(
            generation.get("raw_response", "")
        )

        usage = generation.get("token_usage", {})

        if usage:

            a, b, c = st.columns(3)

            a.metric(
                "Input Tokens",
                usage.get("input_tokens", "N/A")
            )

            b.metric(
                "Output Tokens",
                usage.get("output_tokens", "N/A")
            )

            c.metric(
                "Total Tokens",
                usage.get("total_tokens", "N/A")
            )

            with st.expander("Complete Token Metadata"):

                st.json(usage)

        else:

            st.caption(
                "Token usage metadata is unavailable."
            )

        st.divider()

        # Citation validation
        st.header("7. Citation Validation")

        citation_data = find_stage(
            question_steps,
            "Citation Validation"
        )

        st.subheader("Source Identifier Mapping")

        st.json(
            citation_data.get("source_map", {})
        )

        st.write(
            "Detected citations:",
            citation_data.get("detected_citations", [])
        )

        status = citation_data.get(
            "validation_status",
            "Not completed"
        )

        if status == "Citation identifiers validated":

            st.success(status)

        else:

            st.warning(status)

        st.divider()

        # Final response
        st.header("8. Final Answer")

        final_data = find_stage(
            question_steps,
            "Final Answer"
        )

        st.markdown(
            final_data.get("answer", "No answer generated.")
        )


# ==========================================
# TAB 4: PERFORMANCE
# ==========================================

with time_tab:

    st.header("Pipeline Performance")

    if indexing_steps:

        st.subheader("Document Indexing Performance")

        display_timings(indexing_steps)

    if question_steps:

        st.subheader("Question Answering Performance")

        display_timings(question_steps)

    if not indexing_steps and not question_steps:

        st.info(
            "Process a PDF or ask a question "
            "to collect performance data."
        )


st.divider()

st.caption(
    "All displayed execution data comes from "
    "the current Streamlit session."
)

