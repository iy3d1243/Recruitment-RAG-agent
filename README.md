# CV–JD Matching RAG Agent

An AI-powered recruitment assistant that parses CVs, supports interactive Q&A over retrieved CV context, and scores candidate fit against a Job Description (JD). Works even without a JD for Q&A.

## Features
- Parse CVs (PDF/DOCX/TXT)
- Embed CV chunks (Mistral embeddings)
- FAISS local vector store
- RAG Q&A with Mistral chat model
- Fit scoring vs JD (0–100) + strengths/weaknesses/questions
- Candidate summary and report generation
- Optional Streamlit UI for upload/chat/scoring

## Setup
1. Python 3.10+
2. Install deps:
```bash
pip install -r requirements.txt
```
3. Set environment:
```bash
$Env:MISTRAL_API_KEY = "YOUR_KEY"   # PowerShell
# or
export MISTRAL_API_KEY="YOUR_KEY"   # bash
```

## Run CLI
```bash
python -m src.main --cv data/sample_cv.pdf --jd data/job_description.txt \
  --index data/faiss.index --ask "What are the candidate's Python skills?"
```
- Works without `--jd`; you can still chat and summarize.

## Run UI
```bash
streamlit run src/ui.py
```

## Config
See `config/settings.yaml` and prompts in `config/prompts/`.

## Notes
- Strictly answers from retrieved CV text. If info is missing: "The CV does not contain information about this."
- Uses Mistral API for all generation and embeddings.

