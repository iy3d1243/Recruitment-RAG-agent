import os
from typing import List

import streamlit as st
import os

from embeddings import MistralEmbeddingsClient
from loaders import load_text, chunk_text
from rag_agent import MistralChatClient, RagAgent, load_prompt
from vectorstore import FaissVectorStore
from scoring import evaluate_fit, lexical_similarity, blend_scores
from rapidfuzz import fuzz
from reporting import format_fit_report



def main() -> None:
    st.set_page_config(page_title="CV–JD RAG Assistant", layout="wide")
    st.title("CV–JD Matching RAG Agent")
    
    # Initialize session state for caching
    if "cv_embeddings" not in st.session_state:
        st.session_state.cv_embeddings = None
    if "cv_chunks" not in st.session_state:
        st.session_state.cv_chunks = None
    if "store" not in st.session_state:
        st.session_state.store = None
    if "emb_client" not in st.session_state:
        st.session_state.emb_client = None
    if "agent" not in st.session_state:
        st.session_state.agent = None

    # Sidebar config
    prompts_dir = "config/prompts"
    system_prompt = load_prompt(os.path.join(prompts_dir, "system_prompt.txt"))
    qa_prompt_template = load_prompt(os.path.join(prompts_dir, "qa_prompt.txt"))
    score_prompt_template = load_prompt(os.path.join(prompts_dir, "score_prompt.txt"))

    # Uploaders
    cv_file = st.file_uploader("Upload CV (PDF/DOCX/TXT)", type=["pdf", "docx", "txt"]) 
    
    # Job Description text input
    st.subheader("Job Description (optional)")
    jd_text = st.text_area("Paste job description here:", height=200, placeholder="Enter the job description text...") 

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

    # jd_text is already captured from the text area above

    # API key check
    if not os.getenv("MISTRAL_API_KEY"):
        st.error("MISTRAL_API_KEY is not set. Please set it in your environment and restart the app.")
        return

    # Build store in-memory for session with progress & error handling
    # Use session state to avoid re-embedding on every interaction
    if st.session_state.cv_embeddings is None or st.session_state.cv_chunks != chunks:
        try:
            with st.spinner("Embedding CV chunks (this will be cached for this session)..."):
                if st.session_state.emb_client is None:
                    st.session_state.emb_client = MistralEmbeddingsClient()
                
                try:
                    chunk_embeddings = st.session_state.emb_client.embed_texts(chunks, batch_size=8)
                except Exception:
                    # Rate limit fallback: reduce chunk count and batch size
                    reduced_chunks = chunks[: max(8, len(chunks)//3) ]
                    st.warning("Rate limited while embedding. Retrying with fewer chunks…")
                    chunk_embeddings = st.session_state.emb_client.embed_texts(reduced_chunks, batch_size=4)
                    chunks = reduced_chunks
                
                if not chunk_embeddings:
                    st.error("Failed to embed CV content.")
                    return
                
                # Cache in session state
                st.session_state.cv_embeddings = chunk_embeddings
                st.session_state.cv_chunks = chunks
                
                dim = len(chunk_embeddings[0])
                store = FaissVectorStore(dim=dim, index_path=":memory:")
                store.add(chunk_embeddings, chunks)
                st.session_state.store = store

            if st.session_state.agent is None:
                chat_client = MistralChatClient()
                st.session_state.agent = RagAgent(chat_client, system_prompt, qa_prompt_template, top_k=5)
        except Exception as e:
            st.error(f"Initialization error: {e}")
            return
    else:
        # Use cached embeddings
        store = st.session_state.store
        chunk_embeddings = st.session_state.cv_embeddings
        chunks = st.session_state.cv_chunks

    # Chat interface
    st.subheader("Ask about the candidate")
    query = st.text_input("Your question")
    if st.button("Ask") and query:
        try:
            with st.spinner("Retrieving and generating answer..."):
                retrieved = ""
                try:
                    q_emb = st.session_state.emb_client.embed_texts([query])[0]
                    results = store.search(q_emb, top_k=5)
                    retrieved = "\n---\n".join([t for t, _ in results])
                except Exception:
                    # Fallback: lexical retrieval over chunks
                    st.warning("Rate limited for embeddings. Using lexical retrieval fallback.")
                    scored = [(c, float(fuzz.token_set_ratio(query, c))) for c in chunks]
                    scored.sort(key=lambda x: x[1], reverse=True)
                    retrieved = "\n---\n".join([c for c, _ in scored[:5]])
                if not retrieved:
                    st.warning("No relevant context retrieved from the CV.")
                answer = st.session_state.agent.answer(query, retrieved)
            st.markdown("**Answer:**")
            st.write(answer)
            with st.expander("Retrieved CV context"):
                st.code(retrieved)
        except Exception as e:
            st.error(f"Failed to answer: {e}")

    # Show JD text if provided
    if jd_text and jd_text.strip():
        with st.expander("Job Description (entered)"):
            st.write(jd_text)

    # Fit Scoring section (uses pasted JD if provided)
    st.subheader("Evaluate candidate fit vs JD")
    if not jd_text or not jd_text.strip():
        st.info("Paste a Job Description above to enable fit scoring.")
    else:
        if st.button("Evaluate Fit"):
            try:
                with st.spinner("Scoring candidate vs JD..."):
                    # Retrieve relevant chunks using JD as query; fallback lexical
                    try:
                        q_emb2 = st.session_state.emb_client.embed_texts([jd_text])[0]
                        score_results = store.search(q_emb2, top_k=5)
                        retrieved_for_scoring = "\n---\n".join([t for t, _ in score_results])
                    except Exception:
                        st.warning("Rate limited for embeddings. Using lexical retrieval for scoring.")
                        scored = [(c, float(fuzz.token_set_ratio(jd_text, c))) for c in chunks]
                        scored.sort(key=lambda x: x[1], reverse=True)
                        top = scored[:5]
                        retrieved_for_scoring = "\n---\n".join([c for c, _ in top])
                        score_results = [(c, s/100.0) for c, s in top]

                    # LLM structured evaluation
                    evaluation = evaluate_fit(st.session_state.agent.chat, score_prompt_template, jd_text, retrieved_for_scoring)

                    # Blended numeric score
                    emb_sim = 0.0
                    top_scores = [s for _, s in score_results]
                    if top_scores:
                        emb_sim = max(top_scores)
                    lex_sim = lexical_similarity("\n".join(chunks[:5]), jd_text)
                    overall_score = blend_scores(emb_sim, lex_sim)

                st.markdown("**Structured Evaluation (model JSON):**")
                st.json(evaluation)
                st.markdown("**Fit Report:**")
                st.code(format_fit_report(evaluation, overall_score))
            except Exception as e:
                st.error(f"Failed to score: {e}")


if __name__ == "__main__":
    main()

