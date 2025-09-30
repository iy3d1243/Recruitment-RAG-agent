import os
from typing import List

import streamlit as st
import os

from embeddings import MistralEmbeddingsClient
from loaders import load_text, chunk_text
from rag_agent import MistralChatClient, RagAgent, load_prompt
from vectorstore import FaissVectorStore



def main() -> None:
    st.set_page_config(page_title="CV–JD RAG Assistant", layout="wide")
    st.title("CV–JD Matching RAG Agent")

    # Sidebar config
    prompts_dir = "config/prompts"
    system_prompt = load_prompt(os.path.join(prompts_dir, "system_prompt.txt"))
    qa_prompt_template = load_prompt(os.path.join(prompts_dir, "qa_prompt.txt"))

    # Uploaders
    cv_file = st.file_uploader("Upload CV (PDF/DOCX/TXT)", type=["pdf", "docx", "txt"]) 
    jd_file = st.file_uploader("Upload Job Description (optional)", type=["pdf", "docx", "txt"]) 

    if cv_file is None:
        st.info("Upload a CV to begin.")
        return

    # Save to temp and load
    os.makedirs(".cache", exist_ok=True)
    cv_path = os.path.join(".cache", f"cv_{cv_file.name}")
    with open(cv_path, "wb") as f:
        f.write(cv_file.getbuffer())
    cv_text = load_text(cv_path)
    chunks = chunk_text(cv_text, chunk_size=800, chunk_overlap=150)

    jd_text = None
    if jd_file is not None:
        jd_path = os.path.join(".cache", f"jd_{jd_file.name}")
        with open(jd_path, "wb") as f:
            f.write(jd_file.getbuffer())
        jd_text = load_text(jd_path)

    # API key check
    if not os.getenv("MISTRAL_API_KEY"):
        st.error("MISTRAL_API_KEY is not set. Please set it in your environment and restart the app.")
        return

    # Build store in-memory for session with progress & error handling
    try:
        with st.spinner("Embedding CV chunks..."):
            emb_client = MistralEmbeddingsClient()
            chunk_embeddings = emb_client.embed_texts(chunks, batch_size=16)
            if not chunk_embeddings:
                st.error("Failed to embed CV content.")
                return
            dim = len(chunk_embeddings[0])
            store = FaissVectorStore(dim=dim, index_path=":memory:")
            store.add(chunk_embeddings, chunks)

        chat_client = MistralChatClient()
        agent = RagAgent(chat_client, system_prompt, qa_prompt_template, top_k=5)
    except Exception as e:
        st.error(f"Initialization error: {e}")
        return

    # Chat interface
    st.subheader("Ask about the candidate")
    query = st.text_input("Your question")
    if st.button("Ask") and query:
        try:
            with st.spinner("Retrieving and generating answer..."):
                q_emb = emb_client.embed_texts([query])[0]
                results = store.search(q_emb, top_k=5)
                retrieved = "\n---\n".join([t for t, _ in results])
                if not retrieved:
                    st.warning("No relevant context retrieved from the CV.")
                answer = agent.answer(query, retrieved)
            st.markdown("**Answer:**")
            st.write(answer)
            with st.expander("Retrieved CV context"):
                st.code(retrieved)
        except Exception as e:
            st.error(f"Failed to answer: {e}")

    # Show JD text if provided
    if jd_text:
        with st.expander("Job Description (uploaded)"):
            st.write(jd_text)


if __name__ == "__main__":
    main()

