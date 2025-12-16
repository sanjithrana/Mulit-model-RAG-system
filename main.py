import streamlit as st
import os
from dotenv import load_dotenv
from pathlib import Path
load_dotenv()
from ingestion.chunking import MultiModalChunker

from ingestion.pdf_loader import extract_pdf_elements
from retrieval.retriver import MultiModalRetriever
from genration.gen import GroqLLM

DOCUMENT_PATH = Path("qatar_test_doc.pdf")
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64
TOP_K = 4

# Caching the entire RAG pipeline
@st.cache_resource
def build_rag_pipeline(pdf_path: str):
    st.write(" Step 1: Parsing PDF with PyMuPDF + OCR...")
    elements = extract_pdf_elements(pdf_path)

    st.write(f" Step 2: Chunking {len(elements)} elements...")
    chunker = MultiModalChunker(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = chunker.chunk_elements(elements)

    st.write("Step 3: Building hybrid (FAISS + BM25) index...")
    retriever = MultiModalRetriever()
    retriever.add_documents(chunks)

    return retriever, len(chunks)

def main():
    st.set_page_config(
        page_title="Multi-Modal RAG",
        layout="wide",
        initial_sidebar_state="collapsed"
    )
    
    st.title("Multi-Modal RAG QA System")
    st.markdown(
        "Answers grounded in **text**, **tables**, and **figures** from IMF Article IV reports. "
        "Source citations included. Powered by **PyMuPDF**, **Hybrid Retrieval**, and **Groq (Llama-3.1)**."
    )

    
    if not DOCUMENT_PATH.exists():
        st.error(f"Missing document: `{DOCUMENT_PATH}`. Please place an IMF Article IV PDF in the `documents/` folder.")
        st.stop()

    
    try:
        retriever, n_chunks = build_rag_pipeline(str(DOCUMENT_PATH))
        st.success(f"Ready! Indexed {n_chunks} chunks from IMF report.")
    except Exception as e:
        st.error(f"Pipeline failed: {e}")
        st.exception(e)
        st.stop()

    # User question
    question = st.text_input(
        "Ask a question about the IMF report:",
        placeholder="e.g., What are the key risks to fiscal sustainability mentioned in the report?",
        key="user_question"
    )

    if question:
        with st.spinner(" Retrieving relevant multi-modal evidence..."):
            retrieved = retriever.hybrid_search(question, k=TOP_K)

        with st.spinner("Generating answer with Groq (Llama-3.1 70B)..."):
            llm = GroqLLM()
            answer = llm.generate_answer(question, retrieved)

        # Display answer
        st.subheader("Answer")
        st.write(answer)

        # Show evidence in expandable section
        with st.expander(" Retrieved Evidence (for transparency)"):
            for i, chunk in enumerate(retrieved):
                typ = chunk["type"].upper()
                page = chunk["page"]
                content = chunk["content"]
                st.markdown(f"**[{typ} | Page {page}]**\n\n> {content}\n\n---")

    st.markdown("---")
    st.caption("ℹ️ This demo uses a preloaded IMF Article IV report. Built for the Multi-Modal RAG Assignment.")

if __name__ == "__main__":
    main()