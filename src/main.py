import argparse
import json
import os
from typing import Optional

import yaml

from .embeddings import MistralEmbeddingsClient
from .loaders import load_cv_and_chunk, load_job_description
from .rag_agent import MistralChatClient, RagAgent, load_prompt
from .reporting import format_fit_report
from .scoring import blend_scores, evaluate_fit, lexical_similarity
from .vectorstore import FaissVectorStore


def read_settings(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_retrieved_context(chunks: list[str], indices: list[int]) -> str:
    selected = [chunks[i] for i in indices if 0 <= i < len(chunks)]
    return "\n---\n".join(selected)


def main() -> None:
    parser = argparse.ArgumentParser(description="CV–JD Matching RAG Agent")
    parser.add_argument("--cv", required=True, help="Path to candidate CV (pdf/docx/txt)")
    parser.add_argument("--jd", required=False, default=None, help="Path to job description (txt/pdf/docx)")
    parser.add_argument("--index", required=False, default="data/faiss.index", help="FAISS index path")
    parser.add_argument("--ask", required=False, default=None, help="Recruiter question for Q&A")
    parser.add_argument("--top_k", type=int, default=None, help="Override top_k retrieval")
    parser.add_argument("--config", default="config/settings.yaml", help="Settings YAML path")
    args = parser.parse_args()

    settings = read_settings(args.config)
    chunk_size = int(settings["rag"]["chunk_size"])
    chunk_overlap = int(settings["rag"]["chunk_overlap"])
    top_k = args.top_k or int(settings["rag"]["top_k"])

    prompts_dir = settings["paths"]["prompts_dir"]
    system_prompt = load_prompt(os.path.join(prompts_dir, "system_prompt.txt"))
    qa_prompt_template = load_prompt(os.path.join(prompts_dir, "qa_prompt.txt"))
    score_prompt_template = load_prompt(os.path.join(prompts_dir, "score_prompt.txt"))

    # Load and chunk CV
    chunks = load_cv_and_chunk(args.cv, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if not chunks:
        raise SystemExit("CV text is empty after parsing. Please check the file.")

    # Embeddings
    emb_client = MistralEmbeddingsClient(model=settings["model"]["embedding_model"])
    embeddings = emb_client.embed_texts(chunks)
    if not embeddings:
        raise SystemExit("Failed to obtain embeddings for CV chunks.")

    dim = len(embeddings[0])
    store = FaissVectorStore(dim=dim, index_path=args.index)
    store.load()
    store.add(embeddings, chunks)
    store.save()

    # RAG agent
    chat_client = MistralChatClient(model=settings["model"]["chat_model"])
    agent = RagAgent(chat=chat_client, system_prompt=system_prompt, qa_prompt_template=qa_prompt_template, top_k=top_k)

    # Perform Q&A if requested
    if args.ask:
        q_emb = emb_client.embed_texts([args.ask])[0]
        results = store.search(q_emb, top_k=top_k)
        retrieved_context = "\n---\n".join([t for t, _ in results])
        answer = agent.answer(args.ask, retrieved_context)
        print("Q&A Answer:\n" + answer + "\n")

    # Scoring (works with or without JD; when missing, model notes it)
    jd_text: Optional[str] = load_job_description(args.jd)
    # Use the most relevant K chunks for scoring: reuse the above or run a broad query
    score_query = (jd_text or "overall candidate profile")
    q_emb2 = emb_client.embed_texts([score_query])[0]
    score_results = store.search(q_emb2, top_k=top_k)
    retrieved_for_scoring = "\n---\n".join([t for t, _ in score_results])

    evaluation = evaluate_fit(chat_client, score_prompt_template, jd_text, retrieved_for_scoring)

    # Compute blended score using vector similarity vs JD when provided
    emb_sim = 0.0
    if jd_text:
        jd_emb = emb_client.embed_texts([jd_text])[0]
        # cosine with normalized vectors approximated by IP due to store normalization
        emb_sim = max([s for _, s in store.search(jd_emb, top_k=1)] + [0.0])
    lex_sim = lexical_similarity("\n".join(chunks[:5]), jd_text or "")
    overall_score = blend_scores(emb_sim, lex_sim)

    print("Structured Evaluation (model JSON):")
    print(json.dumps(evaluation, indent=2, ensure_ascii=False))
    print()
    print("Fit Report:")
    print(format_fit_report(evaluation, overall_score))


if __name__ == "__main__":
    main()

