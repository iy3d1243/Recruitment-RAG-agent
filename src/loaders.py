import os
import re
from typing import List, Optional, Tuple

from pdfminer.high_level import extract_text as pdf_extract_text
from docx import Document


def load_text_from_pdf(path: str) -> str:
    return pdf_extract_text(path) or ""


def load_text_from_docx(path: str) -> str:
    doc = Document(path)
    return "\n".join(p.text.strip() for p in doc.paragraphs if p.text) or ""


def load_text_from_txt(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def load_text(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return load_text_from_pdf(path)
    if ext in (".docx",):
        return load_text_from_docx(path)
    return load_text_from_txt(path)


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def split_into_sentences(text: str) -> List[str]:
    # Simple sentence splitter
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def chunk_text(text: str, chunk_size: int = 800, chunk_overlap: int = 150) -> List[str]:
    text = normalize_whitespace(text)
    if not text:
        return []
    # Use rough character-based chunking preserving sentence boundaries
    sentences = split_into_sentences(text)
    chunks: List[str] = []
    current: List[str] = []
    current_len = 0
    for sent in sentences:
        if current_len + len(sent) + 1 > chunk_size and current:
            chunks.append(" ".join(current))
            # Start overlap window from end of last chunk
            overlap_text = chunks[-1][-chunk_overlap:]
            current = [overlap_text]
            current_len = len(overlap_text)
        current.append(sent)
        current_len += len(sent) + 1
    if current:
        chunks.append(" ".join(current))
    return [c.strip() for c in chunks if c.strip()]


def load_cv_and_chunk(cv_path: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    raw = load_text(cv_path)
    return chunk_text(raw, chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def load_job_description(jd_path: Optional[str]) -> Optional[str]:
    if not jd_path:
        return None
    if not os.path.exists(jd_path):
        return None
    return load_text(jd_path)


def read_file_safe(path: str) -> Tuple[Optional[str], Optional[str]]:
    try:
        return load_text(path), None
    except Exception as e:  # noqa: BLE001
        return None, str(e)

