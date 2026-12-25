import streamlit as st
import tempfile
import os
import hashlib

from src.loader import load_pdf
from src.chunker import split_documents
from src.embedder import get_embedding_model
from src.vectordb import create_vector_db
from src.retriever import retrieve_documents
from src.rag_pipeline import create_prompt
from src.llm import load_llm, generate_answer
from src.reranker import load_reranker,rerank_documents


# Configure the application
st.set_page_config(
    page_title="PDF AI Assistant",
    page_icon="📄"
)

st.title("Chat With PDF")

st.write("Upload a PDF and ask questions about its content.")


# Load models once and reuse them
@st.cache_resource
def load_models():
    embedding_model = get_embedding_model()

    tokenizer, model = load_llm()

    reranker = load_reranker()

    return embedding_model, tokenizer, model, reranker


# PDF uploader
uploaded_file = st.file_uploader(
    "Choose a PDF file",
    type="pdf"
)

# Question input
question = st.text_input(
    "Ask a question about your PDF"
)

# Generate answer button
if st.button("Generate Answer"):

    if uploaded_file is None:
        st.warning("Please upload a PDF.")

    elif not question.strip():
        st.warning("Please enter a question.")

    else:

        with st.spinner("Processing your question..."):

            temp_path = None

            try:
                # Read the uploaded PDF
                pdf_bytes = uploaded_file.getvalue()
                pdf_id = hashlib.sha256(pdf_bytes).hexdigest()

                # Load embedding and language models
                embedding_model, tokenizer, model, reranker = load_models()

                # Process the PDF only if it has changed
                if st.session_state.get("pdf_id") != pdf_id:

                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=".pdf"
                    ) as temp_file:

                        temp_file.write(pdf_bytes)
                        temp_path = temp_file.name

                    documents = load_pdf(temp_path)

                    chunks = split_documents(documents)

                    vector_db = create_vector_db(
                        chunks,
                        embedding_model
                    )

                    st.session_state["pdf_id"] = pdf_id
                    st.session_state["chunks"] = chunks
                    st.session_state["vector_db"] = vector_db

                # Retrieve saved PDF information
                chunks = st.session_state["chunks"]
                vector_db = st.session_state["vector_db"]

                # Retrieve relevant chunks
                candidate_docs = retrieve_documents(
                    question,
                    chunks,
                    vector_db,
                    k=10
                )

                ranked_results = rerank_documents(
                    question,
                    candidate_docs,
                    reranker,
                    top_k=3
                )

                retrieved_docs = [
                    doc for doc, score in ranked_results
                ]
                

                # Construct prompt
                prompt = create_prompt(
                    question,
                    retrieved_docs
                )

                # Generate answer
                answer = generate_answer(
                    prompt,
                    tokenizer,
                    model
                )

                # Display answer
                st.subheader("Generated Answer")
                st.write(answer)

                # Display sources
                st.subheader("Retrieved Source Pages")

                pages = sorted({
                    str(doc.metadata.get("page_label", "Unknown"))
                    for doc in retrieved_docs
                })

                st.write(", ".join(pages))

                with st.expander("View Retrieved Evidence"):

                    for i, doc in enumerate(retrieved_docs):

                        page = doc.metadata.get(
                            "page_label",
                            "Unknown"
                        )

                        st.markdown(
                            f"**Source {i + 1} | Page {page}**"
                        )

                        st.write(doc.page_content)

                        st.divider()

            except Exception as error:
                st.error(f"Unable to process the PDF: {error}")

            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)