
import streamlit as st
import tempfile
import os

from rag_pipeline import (
    prepare_pdf,
    retrieve_context,
    generate_answer
)


# -------------------------------
# PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="DocuMind | PDF AI Assistant",
    page_icon="📚",
    layout="wide"
)


# -------------------------------
# SESSION STATE
# -------------------------------

if "chunks" not in st.session_state:
    st.session_state.chunks = None

if "embeddings" not in st.session_state:
    st.session_state.embeddings = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None


# -------------------------------
# CUSTOM CSS
# -------------------------------

st.markdown("""
<style>
    .main-title {
        font-size: 38px;
        font-weight: 750;
        color: #4F46E5;
        text-align: center;
    }

    .subtitle {
        text-align: center;
        color: #888888;
        font-size: 16px;
        margin-bottom: 25px;
    }
</style>
""", unsafe_allow_html=True)


# -------------------------------
# MAIN HEADER
# -------------------------------

st.markdown(
    '<div class="main-title"> DocuMind</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Your Intelligent PDF Question-Answering Assistant</div>',
    unsafe_allow_html=True
)

st.divider()


# -------------------------------
# SIDEBAR
# -------------------------------

with st.sidebar:

    st.header("Upload Document")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"]
    )

    if uploaded_file is not None:

        st.success(f"Selected: {uploaded_file.name}")

        if st.button("Process PDF", use_container_width=True):

            temp_path = None

            try:
                with st.spinner(
                    "Reading PDF and generating embeddings..."
                ):

                    # Save uploaded PDF temporarily
                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=".pdf"
                    ) as temp_file:

                        temp_file.write(uploaded_file.getvalue())
                        temp_path = temp_file.name

                    # Prepare PDF knowledge base
                    chunks, embeddings = prepare_pdf(temp_path)

                    if chunks and embeddings is not None:

                        st.session_state.chunks = chunks
                        st.session_state.embeddings = embeddings
                        st.session_state.pdf_name = uploaded_file.name

                        # Clear previous conversation
                        st.session_state.chat_history = []

                        st.success("PDF processed successfully!")

                    else:
                        st.error(
                            "No readable text found in this PDF."
                        )

            except Exception as e:
                st.error(f"Error processing PDF: {e}")

            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

    st.divider()

    st.subheader("Document Status")

    if st.session_state.chunks is not None:

        st.success("Document ready")

        st.write(
            f"**File:** {st.session_state.pdf_name}"
        )

        st.write(
            f"**Total chunks:** {len(st.session_state.chunks)}"
        )

        if st.button("Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

    else:
        st.info("Upload and process a PDF to begin.")


# -------------------------------
# MAIN CHAT INTERFACE
# -------------------------------

st.subheader(" Ask Your PDF")

if st.session_state.chunks is None:

    st.info(
        " Upload a PDF from the sidebar and click Process PDF "
        "to start asking questions."
    )

else:

    st.success(
        f"Currently chatting with: {st.session_state.pdf_name}"
    )

    # Display previous messages
    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            # Display retrieved passages
            if message["role"] == "assistant" and message.get("sources"):

                with st.expander("View retrieved PDF passages"):

                    for i, source in enumerate(
                        message["sources"], start=1
                    ):

                        st.markdown(
                            f"**Source {i} — Page {source['page']}**"
                        )

                        st.write(source["text"])

                        st.caption(
                            f"Similarity: {source['score']:.4f}"
                        )

    # Chat input
    question = st.chat_input(
        "Ask anything about your PDF..."
    )

    if question:

        # Display user question
        with st.chat_message("user"):
            st.markdown(question)

        st.session_state.chat_history.append({
            "role": "user",
            "content": question
        })

        # Retrieve and generate answer
        with st.chat_message("assistant"):

            with st.spinner("Thinking..."):

                try:

                    # Retrieve relevant chunks
                    results = retrieve_context(
                        question,
                        st.session_state.embeddings,
                        st.session_state.chunks
                    )

                    # Generate answer using Groq
                    answer = generate_answer(
                        question,
                        results
                    )

                    st.markdown(answer)

                    with st.expander("View retrieved PDF passages"):

                        for i, source in enumerate(
                            results, start=1
                        ):

                            st.markdown(
                                f"**Source {i} — Page {source['page']}**"
                            )

                            st.write(source["text"])

                            st.caption(
                                f"Similarity: {source['score']:.4f}"
                            )

                    # Save assistant response
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": results
                    })

                except Exception as e:

                    st.error(f"Something went wrong: {e}")
