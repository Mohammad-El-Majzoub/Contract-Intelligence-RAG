"""
Contract Intelligence Assistant
================================
Retrieval-Augmented Generation (RAG) system for contract Q&A and summarization
on user-uploaded PDF or TXT contracts.
Pipeline:
  1. Text extraction (PyMuPDF for PDF, plain read for TXT)
  2. Clause-aware chunking (numbered + ALL-CAPS headings, with merge pass)
  3. Hybrid retrieval: BM25 keyword + dense semantic (FAISS, all-MiniLM-L6-v2)
  4. Cross-encoder reranking (ms-marco-MiniLM-L-6-v2)
  5. LLM generation (Llama 3.1 8B) with refusal logic and evidence citations
LLM Backend:
  - Local development: Ollama (auto-detected when SPACE_ID env var is missing)
  - HF Space deployment: Groq API (uses GROQ_API_KEY environment variable)
Document review only. Not legal advice.
"""

import os
import re
from pathlib import Path

import faiss
import fitz
import gradio as gr
import numpy as np
import pandas as pd
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer


# =============================================================================
# LLM Backend (Ollama for local dev, Groq for HF Space deployment)
# =============================================================================
LLM_MODEL_OLLAMA = "llama3.1:8b"
LLM_MODEL_GROQ   = "llama-3.1-8b-instant"

# Auto-detect: HF Space sets SPACE_ID env var; local dev does not.
RUNNING_ON_HF = os.environ.get("SPACE_ID") is not None
LLM_BACKEND = "groq" if RUNNING_ON_HF else "ollama"

print(f"[LLM] Backend: {LLM_BACKEND} ({'HF Space' if RUNNING_ON_HF else 'local'})")

if LLM_BACKEND == "ollama":
    import ollama
    LLM_MODEL = LLM_MODEL_OLLAMA
    _groq_client = None
else:
    from groq import Groq
    LLM_MODEL = LLM_MODEL_GROQ
    _groq_api_key = (os.environ.get("GROQ_API_KEY") or "").strip()
    if not _groq_api_key:
        raise RuntimeError(
            "GROQ_API_KEY environment variable is required for HF Space deployment. "
            "Add it under HF Space Settings -> Secrets."
        )
    _groq_client = Groq(api_key=_groq_api_key)


def _llm_chat(system_prompt: str, user_prompt: str,
              temperature: float = 0.1, max_tokens: int = 400) -> str:
    """Unified LLM call. Routes to Ollama (local) or Groq (deployed)."""
    if LLM_BACKEND == "ollama":
        response = ollama.chat(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
            options={
                "temperature": temperature,
                "num_predict": max_tokens,
                "top_p": 0.9,
            },
        )
        return response["message"]["content"].strip()
    else:
        response = _groq_client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=0.9,
        )
        return response.choices[0].message.content.strip()


def generate_llm_answer(query: str, reranked_df: pd.DataFrame, max_chunks: int = 5) -> str:
    """
    LLM-based grounded Q&A over reranked contract chunks.
    Returns either a natural-language answer or the literal string 'NOT_FOUND'.
    """
    if reranked_df is None or reranked_df.empty:
        return "NOT_FOUND"

    top = reranked_df.head(max_chunks)

    evidence_blocks = []
    for i, row in enumerate(top.itertuples(), start=1):
        heading = getattr(row, "clause_heading", "Unknown clause")
        text = str(getattr(row, "chunk_text", "")).strip()
        evidence_blocks.append(f"[Evidence {i}] (Clause: {heading})\n{text}")
    evidence_text = "\n\n".join(evidence_blocks)

    system_prompt = (
        "You are a contract analysis assistant. "
        "Answer the user's question using ONLY the contract evidence below. "
        "Rules:\n"
        "1. If the evidence does not contain the answer, reply exactly: NOT_FOUND\n"
        "2. Do NOT invent facts, numbers, dates, or clauses not in the evidence.\n"
        "3. Quote specific terms (percentages, days, amounts) directly when relevant.\n"
        "4. Keep answers concise - 2 to 4 sentences.\n"
        "5. After your answer, cite the evidence numbers used, e.g. [Evidence 1, 3]."
    )

    user_prompt = (
        f"CONTRACT EVIDENCE:\n{evidence_text}\n\n"
        f"QUESTION: {query}\n\n"
        "ANSWER (or NOT_FOUND if evidence is insufficient):"
    )

    return _llm_chat(system_prompt, user_prompt, temperature=0.1, max_tokens=400)


def generate_llm_summary(chunks_df: pd.DataFrame, max_chunks: int = 20) -> str:
    """LLM-based structured contract summary across the top contract chunks."""
    if chunks_df is None or chunks_df.empty:
        return "Cannot summarize: no contract content found."

    top = chunks_df.head(max_chunks)

    section_blocks = []
    for i, row in enumerate(top.itertuples(), start=1):
        heading = getattr(row, "clause_heading", f"Section {i}")
        text = str(getattr(row, "chunk_text", "")).strip()
        section_blocks.append(f"[Section {i}: {heading}]\n{text}")
    sections_text = "\n\n".join(section_blocks)

    system_prompt = (
        "You are a contract analysis assistant. "
        "Produce a concise structured summary of the contract sections below. "
        "Rules:\n"
        "1. Use ONLY information explicitly stated in the sections.\n"
        "2. Do NOT invent parties, dates, amounts, or jurisdictions.\n"
        "3. Format the summary using these markdown headings exactly. "
        "If a field cannot be determined, write 'Not specified.':\n"
        "   ### Parties\n"
        "   ### Purpose\n"
        "   ### Term / Duration\n"
        "   ### Payment Terms\n"
        "   ### Termination\n"
        "   ### Governing Law\n"
        "   ### Key Obligations\n"
        "4. Keep each field to 1-2 short sentences."
    )

    user_prompt = (
        f"CONTRACT SECTIONS:\n\n{sections_text}\n\n"
        "Produce the structured summary now:"
    )

    return _llm_chat(system_prompt, user_prompt, temperature=0.2, max_tokens=700)


try:
    import clause_engine
except Exception:
    clause_engine = None


# =============================================================================
# Configuration
# =============================================================================
APP_TITLE = "Contract Intelligence Assistant"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Chunking
MAX_WORDS = 350
OVERLAP_WORDS = 60
MIN_WORDS = 40
TARGET_MIN_WORDS = 120
TARGET_MAX_WORDS = 350

# Retrieval
INTERNAL_TOP_K = 15
INTERNAL_RERANK_N = 5

# Refusal — uses RAW cross-encoder rerank score (not min-max normalized).
RERANK_REFUSAL_THRESHOLD = -3.0       # general questions
RERANK_HARD_NEG_THRESHOLD = 1.0       # hard-negative topics: stricter

SUPPORTED_EXTENSIONS = {".pdf", ".txt"}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =============================================================================
# Models
# =============================================================================
embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME, device=DEVICE)
_reranker = None


def get_reranker():
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANKER_MODEL_NAME, device=DEVICE)
    return _reranker


CONTRACT_CACHE = {}


# =============================================================================
# Hard-negative keyword filter
# =============================================================================
UNSUPPORTED_KEYWORDS = [
    "cryptocurrency", "bitcoin", "ethereum", "stock option",
    "medical insurance", "aircraft leasing", "weapons",
    "hospital patient", "university tuition", "maritime shipping",
    "laboratory clinical", "tax exemption",
]


def looks_like_unsupported_question(query: str) -> bool:
    q = str(query).lower()
    return any(keyword in q for keyword in UNSUPPORTED_KEYWORDS)


# =============================================================================
# Text extraction & cleaning
# =============================================================================
def extract_text_from_pdf(file_path: str) -> str:
    doc = fitz.open(file_path)
    pages = [page.get_text("text") or "" for page in doc]
    doc.close()
    return "\n\n".join(pages)


def extract_text_from_txt(file_path: str) -> str:
    return Path(file_path).read_text(encoding="utf-8", errors="ignore")


def clean_contract_text(text: str) -> str:
    text = "" if text is None else str(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    lines = [line.strip() for line in text.split("\n")]
    return "\n".join(lines).strip()


# =============================================================================
# Heading detection — numbered + ALL-CAPS
# =============================================================================
NUMBERED_HEADING = re.compile(
    r"""(?im)^\s*(
        (?:\d{1,2}[\.\)])
        |(?:section\s+\d{1,2})
        |(?:article\s+\d{1,2})
    )[\s:\-–—]+([A-Za-z][A-Za-z0-9 ,/&()\-]{2,100})\s*$""",
    re.VERBOSE,
)

ALLCAPS_HEADING = re.compile(
    r"^\s*([A-Z][A-Z0-9 &/\-]{4,80})\s*$",
    re.MULTILINE,
)

TITLECASE_HEADING = re.compile(
    r"(?m)^\s*([A-Z][A-Za-z0-9 ,/&()'\-]{3,80})\s*$"
)

INLINE_NUMBERED_CLAUSE = re.compile(
    r"(?m)(?:^|\n|(?<=[.!?])\s+)(\d{1,2})\.\s+((?:\([a-z]\)\s*)?[A-Z][^\n]{2,180})"
)


def _normalize_heading_spacing(title: str) -> str:
    title = str(title).replace("\x00", "")
    title = re.sub(r"\b([A-Z])\s+([a-z]{2,})\b", r"\1\2", title)
    title = re.sub(r"\btax es\b", "taxes", title, flags=re.IGNORECASE)
    title = re.sub(r"\bex pense\b", "expense", title, flags=re.IGNORECASE)
    title = re.sub(r"\bex penses\b", "expenses", title, flags=re.IGNORECASE)
    title = re.sub(r"\s+", " ", title).strip()
    return title


def _clean_inline_clause_heading(number: str, clause_start: str) -> str:
    title = _normalize_heading_spacing(clause_start)
    title = re.sub(r"^\(?[a-z]\)?[\.)]\s*", "", title, flags=re.IGNORECASE)
    title = re.sub(r"\[[^\]]*\]", " ", title)
    title = re.sub(r"\([^)]*strike[^)]*\)", " ", title, flags=re.IGNORECASE)
    title = re.sub(r"\$?\s*_{2,}", " ", title)
    title = re.sub(r"\$+", " ", title)
    title = re.sub(r"\s+", " ", title).strip()
    title_lc = title.lower()

    if number == "3" and "purchase price" in title_lc and "paid as follows" in title_lc:
        return "3. Purchase Price Payment Structure"

    candidate = re.split(r"[.;:]", title, maxsplit=1)[0]
    candidate = re.split(r",", candidate, maxsplit=1)[0]
    candidate = re.split(
        r"\s+(?:shall|is|are|will|must|may|provided|subject|in the form of|payable)\b",
        candidate,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip()

    if len(candidate.split()) < 2:
        candidate_lc = candidate.lower()
        if candidate_lc in {"possession"}:
            pass
        elif title_lc.startswith("seller shall deliver"):
            candidate = "Title Commitment and Documents"
        else:
            candidate = " ".join(title.split()[:8]).strip()
    if not candidate:
        candidate = "Clause"
    candidate = " ".join(candidate.split()[:10])
    return f"{number}. {candidate}"


def _looks_like_titlecase_heading(title: str) -> bool:
    title = _normalize_heading_spacing(title)
    low = title.lower()
    if len(title.split()) > 10:
        return False
    if any(token in title for token in ["____", "_____", "$", ":"]):
        return False
    if title.endswith((".", ";", ",")):
        return False
    if low.startswith(("to ", "date ", "seller ", "purchaser ", "county ", "state ")):
        return False
    if len(title.split()) > 3 and not any(
        word in low for word in ["contract", "offer", "agreement", "terms", "conditions"]
    ):
        return False
    return True


def find_all_headings(text: str):
    candidates = []
    for m in INLINE_NUMBERED_CLAUSE.finditer(text):
        start = m.start(1)
        heading = _clean_inline_clause_heading(m.group(1), m.group(2))
        candidates.append((start, m.end(1), heading))
    for m in NUMBERED_HEADING.finditer(text):
        candidates.append((m.start(), m.end(), m.group(0).strip()))
    for m in TITLECASE_HEADING.finditer(text):
        title = _normalize_heading_spacing(m.group(1).strip())
        if not _looks_like_titlecase_heading(title):
            continue
        candidates.append((m.start(), m.end(), title))
    for m in ALLCAPS_HEADING.finditer(text):
        title = m.group(1).strip()
        if len(title.split()) > 10:
            continue
        candidates.append((m.start(), m.end(), title))
    seen_starts = set()
    out = []
    for start, end, h in sorted(candidates, key=lambda x: x[0]):
        if any(abs(start - seen) <= 2 for seen in seen_starts):
            continue
        seen_starts.add(start)
        out.append((start, end, h))
    return out


# =============================================================================
# Chunking
# =============================================================================
def split_words_with_overlap(text: str) -> list[str]:
    words = str(text).split()
    if not words:
        return []
    if len(words) <= MAX_WORDS:
        return [" ".join(words)]
    step = MAX_WORDS - OVERLAP_WORDS
    chunks = []
    for start in range(0, len(words), step):
        end = start + MAX_WORDS
        chunk_words = words[start:end]
        if len(chunk_words) >= MIN_WORDS:
            chunks.append(" ".join(chunk_words))
        if end >= len(words):
            break
    return chunks


def clause_aware_chunk_contract(text: str) -> list[dict]:
    text = str(text).strip()
    if not text:
        return []
    matches = find_all_headings(text)
    chunks = []

    if not matches:
        for i, ct in enumerate(split_words_with_overlap(text), start=1):
            chunks.append({
                "clause_heading": "Section",
                "chunk_text": ct,
                "chunk_part": i,
                "chunking_method": "word_fallback",
            })
        return chunks

    intro_text = text[: matches[0][0]].strip()
    if len(intro_text.split()) >= MIN_WORDS:
        for i, ct in enumerate(split_words_with_overlap(intro_text), start=1):
            chunks.append({
                "clause_heading": "Introduction",
                "chunk_text": ct,
                "chunk_part": i,
                "chunking_method": "intro",
            })

    for idx, (start, _end, heading) in enumerate(matches):
        section_end = matches[idx + 1][0] if idx + 1 < len(matches) else len(text)
        section_text = text[start:section_end].strip()
        for part_index, ct in enumerate(split_words_with_overlap(section_text), start=1):
            chunks.append({
                "clause_heading": heading,
                "chunk_text": ct,
                "chunk_part": part_index,
                "chunking_method": "clause_heading",
            })
    return chunks


def merge_small_clause_chunks(raw_chunks: list[dict]) -> list[dict]:
    merged = []
    buf_texts, buf_headings = [], []
    buf_words = 0
    part = 1

    def flush():
        nonlocal part, buf_texts, buf_headings, buf_words
        if buf_texts:
            merged.append({
                "clause_heading": " + ".join(buf_headings),
                "chunk_text": "\n\n".join(buf_texts),
                "chunk_part": part,
                "chunking_method": "merged_clause",
            })
            part += 1
            buf_texts, buf_headings, buf_words = [], [], 0

    for ch in raw_chunks:
        ct = str(ch["chunk_text"]).strip()
        ch_h = str(ch["clause_heading"]).strip()
        cw = len(ct.split())
        if cw >= TARGET_MIN_WORDS:
            flush()
            merged.append({
                "clause_heading": ch_h,
                "chunk_text": ct,
                "chunk_part": part,
                "chunking_method": ch.get("chunking_method", "clause_heading"),
            })
            part += 1
            continue
        if buf_texts and (buf_words + cw > TARGET_MAX_WORDS):
            flush()
        buf_texts.append(ct)
        buf_headings.append(ch_h)
        buf_words += cw
        if buf_words >= TARGET_MIN_WORDS:
            flush()
    flush()
    return merged


# =============================================================================
# Tokenization & helpers
# =============================================================================
def simple_tokenize(text: str) -> list[str]:
    return re.findall(r"\b[a-z0-9]+\b", str(text).lower())


def min_max_normalize(scores: np.ndarray) -> np.ndarray:
    scores = np.array(scores, dtype=np.float32)
    if scores.max() - scores.min() < 1e-9:
        return np.zeros_like(scores)
    return (scores - scores.min()) / (scores.max() - scores.min())


def file_cache_key(file_path: str) -> tuple:
    p = Path(file_path)
    s = p.stat()
    return (str(p), s.st_size, s.st_mtime)


# =============================================================================
# Per-contract index builder
# =============================================================================
def build_contract_index(file_path: str):
    if file_path is None:
        raise ValueError("Please upload a PDF or TXT contract first.")

    key = file_cache_key(file_path)
    if key in CONTRACT_CACHE:
        return CONTRACT_CACHE[key]

    file_name = Path(file_path).name
    ext = Path(file_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError("Unsupported file type. Please upload a PDF or TXT file.")

    raw_text = extract_text_from_pdf(file_path) if ext == ".pdf" else extract_text_from_txt(file_path)
    clean_text = clean_contract_text(raw_text)
    if len(clean_text.split()) < 30:
        raise ValueError("The uploaded file does not contain enough readable text.")

    raw_chunks = clause_aware_chunk_contract(clean_text)
    merged_chunks = merge_small_clause_chunks(raw_chunks)

    rows = []
    for chunk_id, ch in enumerate(merged_chunks):
        ct = ch["chunk_text"]
        rows.append({
            "file_name": file_name,
            "chunk_id": chunk_id,
            "clause_heading": ch["clause_heading"],
            "chunk_text": ct,
            "chunk_word_count": len(ct.split()),
            "retrieval_text": (
                f"File: {file_name}\n"
                f"Clause Heading: {ch['clause_heading']}\n"
                f"Clause Text: {ct}"
            ),
        })

    chunks_df = pd.DataFrame(rows)
    tokenized = [simple_tokenize(t) for t in chunks_df["retrieval_text"].tolist()]
    bm25 = BM25Okapi(tokenized)
    embeddings = embedding_model.encode(
        chunks_df["retrieval_text"].tolist(),
        batch_size=64,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype("float32")
    faiss_idx = faiss.IndexFlatIP(embeddings.shape[1])
    faiss_idx.add(embeddings)

    index_data = {
        "file_name": file_name,
        "chunks_df": chunks_df,
        "bm25_index": bm25,
        "faiss_index": faiss_idx,
        "chunk_count": len(chunks_df),
        "word_count": len(clean_text.split()),
    }
    CONTRACT_CACHE.clear()
    CONTRACT_CACHE[key] = index_data
    return index_data


# =============================================================================
# Hybrid retrieval & reranking
# =============================================================================
def hybrid_retrieve_uploaded_contract(query, chunks_df, bm25_index, faiss_index, top_k=INTERNAL_TOP_K):
    query_tokens = simple_tokenize(query)
    bm25_scores = bm25_index.get_scores(query_tokens)

    query_emb = embedding_model.encode(
        [query], normalize_embeddings=True, convert_to_numpy=True,
    ).astype("float32")

    sem_scores, sem_indices = faiss_index.search(query_emb, len(chunks_df))
    sem_full = np.zeros(len(chunks_df), dtype=np.float32)
    for i, s in zip(sem_indices[0], sem_scores[0]):
        sem_full[i] = s

    final_scores = (0.45 * min_max_normalize(bm25_scores)) + (0.55 * min_max_normalize(sem_full))
    top_idx = np.argsort(final_scores)[::-1][:top_k]

    res = chunks_df.iloc[top_idx].copy()
    res["hybrid_score"] = final_scores[top_idx]
    return res


def rerank_chunks(query, retrieved_df, top_n=INTERNAL_RERANK_N):
    if retrieved_df.empty:
        return retrieved_df
    try:
        m = get_reranker()
        pairs = [[query, str(t)] for t in retrieved_df["chunk_text"].tolist()]
        scores = m.predict(pairs)
        out = retrieved_df.copy()
        out["rerank_score"] = scores
        return out.sort_values("rerank_score", ascending=False).head(top_n)
    except Exception:
        out = retrieved_df.copy()
        out["rerank_score"] = out["hybrid_score"]
        return out.sort_values("rerank_score", ascending=False).head(top_n)


# =============================================================================
# Heading display helpers (used by generate_answer)
# =============================================================================
def _clean_heading_for_display(heading: str) -> str:
    """Strip leading numbers ('1.', 'Section 1:') from a heading for nicer display."""
    h = re.sub(
        r"^(?:\d{1,2}[\.\)]|section\s+\d{1,2}|article\s+\d{1,2})[\s:\-–—]*",
        "",
        str(heading),
        flags=re.IGNORECASE,
    ).strip()
    return h or str(heading).strip()


def _extract_section_text(chunk_text: str, target_heading: str) -> str:
    """
    In a merged chunk like "1. Job Description + 2. Payment Terms",
    extract only the target section.
    """
    cleaned = re.sub(r"\s+", " ", str(chunk_text)).strip()
    target_clean = _clean_heading_for_display(target_heading).lower()

    parts = re.split(r"(?=\b\d{1,2}\.\s+[A-Z])", cleaned)
    parts = [p.strip() for p in parts if p.strip()]
    if not parts or len(parts) == 1:
        return cleaned

    target_words = {w for w in re.findall(r"\b[a-z]+\b", target_clean) if len(w) > 2}

    best_part = None
    best_overlap = 0
    for p in parts:
        first_words = set(re.findall(r"\b[a-z]+\b", p[:160].lower()))
        overlap = len(target_words & first_words)
        if overlap > best_overlap:
            best_overlap = overlap
            best_part = p

    return best_part if best_part and best_overlap >= 1 else cleaned


# =============================================================================
# Answer generation
# =============================================================================
def _format_answer_block(title: str, body: str) -> str:
    lines = [
        "### ✅ Answer",
        "",
        f"**📍 {title}**",
        "",
        body.strip(),
    ]
    return "\n".join(lines)


def generate_answer(query: str, reranked_df: pd.DataFrame, chunks_df: pd.DataFrame) -> str:
    """
    LLM-based grounded answer generation using Llama 3.1 (Ollama or Groq).
    Flow:
      1. If retrieval rerank score is below the refusal threshold -> refuse.
      2. Otherwise, pass the top reranked chunks to the LLM with strict grounding rules.
      3. If the LLM itself replies "NOT_FOUND", surface a clean refusal.
      4. Otherwise, format the LLM answer with a header derived from the top clause.
    """
    best_rerank = (
        float(reranked_df["rerank_score"].max())
        if not reranked_df.empty and "rerank_score" in reranked_df.columns
        else -999.0
    )

    # 1) Hard-negative refusal at the retrieval level (before calling the LLM)
    if looks_like_unsupported_question(query):
        if best_rerank < RERANK_HARD_NEG_THRESHOLD:
            return (
                "### ❌ Not Found\n"
                "This contract does not appear to mention this topic."
            )

    # 2) General retrieval-level refusal
    if reranked_df.empty or best_rerank < RERANK_REFUSAL_THRESHOLD:
        return (
            "### ❌ Not Found\n"
            "I could not find clear information about this in the uploaded contract."
        )

    # 3) LLM generation
    raw_answer = generate_llm_answer(query, reranked_df, max_chunks=5)

    # 4) LLM-level refusal (model itself says NOT_FOUND)
    if raw_answer.strip().upper().startswith("NOT_FOUND"):
        return (
            "### ❌ Not Found\n"
            "I could not find clear information about this in the uploaded contract."
        )

    # 5) Format with a header derived from the top reranked clause
    top_row = reranked_df.iloc[0]
    top_heading = str(top_row.get("clause_heading", "Answer")).strip()
    display_heading = _clean_heading_for_display(top_heading)
    if clause_engine is not None:
        try:
            section_for_heading = _extract_section_text(str(top_row["chunk_text"]), top_heading)
            normalized_heading = clause_engine.display_heading(top_heading, section_for_heading)
            if normalized_heading:
                display_heading = normalized_heading
        except Exception:
            pass

    return _format_answer_block(display_heading or "Answer", raw_answer)


# =============================================================================
# Summary
# =============================================================================
def summarize_contract(file_obj):
    """
    LLM-based structured contract summary using Llama 3.1 (Ollama or Groq).
    """
    if file_obj is None:
        return "### ⚠️ No File\nPlease upload a PDF or TXT contract first."
    try:
        index_data = build_contract_index(file_obj)
        chunks_df = index_data["chunks_df"]

        if chunks_df is None or chunks_df.empty:
            return "### ❌ Error\nNo readable content found in the uploaded contract."

        lines = ["## 📄 Contract Summary", ""]

        # Blank-template detection
        all_text = " ".join(chunks_df["chunk_text"].astype(str).tolist()).lower()
        if "____" in all_text or "[blank]" in all_text or "not specified" in all_text:
            lines.append(
                "**Document status:** This appears to be a blank contract template. "
                "Several fields and option selections are not completed in the uploaded PDF."
            )
            lines.append("")

        # LLM-generated structured summary
        llm_summary = generate_llm_summary(chunks_df, max_chunks=20)
        lines.append(llm_summary)
        lines.append("")

        return "\n".join(lines)
    except Exception as e:
        return f"### ❌ Error\n```\n{e}\n```"


def answer_question(file_obj, question):
    if file_obj is None:
        return "### ⚠️ No File\nPlease upload a PDF or TXT contract first."
    if not question or len(str(question).strip()) < 3:
        return "### ⚠️ No Question\nPlease enter a question about the uploaded contract."
    try:
        index_data = build_contract_index(file_obj)
        retrieved_df = hybrid_retrieve_uploaded_contract(
            question,
            index_data["chunks_df"],
            index_data["bm25_index"],
            index_data["faiss_index"],
        )
        reranked_df = rerank_chunks(question, retrieved_df)
        return generate_answer(question, reranked_df, index_data["chunks_df"])
    except Exception as e:
        return f"### ❌ Error\n```\n{e}\n```"


# =============================================================================
# UI
# =============================================================================
CUSTOM_CSS = """
:root {
  --accent-1: #ff6b00;
  --accent-1-soft: #ff8a3d;
  --accent-2: #7c3aed;
  --bg-deep: #0a0a0f;
  --surface: rgba(255, 255, 255, 0.045);
  --surface-strong: rgba(255, 255, 255, 0.08);
  --border: rgba(255, 255, 255, 0.10);
  --text-primary: #ffffff;
  --text-muted: rgba(255, 255, 255, 0.65);
  --radius: 22px;
  --radius-sm: 14px;
}
/* ========= Main layout ========= */
.gradio-container,
.gradio-container.gradio-container,
.app,
.main {
  max-width: 100% !important;
  width: 100% !important;
  margin: 0 !important;
  padding: 20px 28px 28px 28px !important;
  font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif !important;
}
/* ========= Hero ========= */
.hero {
  text-align: center;
  padding: 30px 28px 28px 28px;
  margin: 0 0 20px 0;
  border-radius: 24px;
  background:
    radial-gradient(circle at 18% 22%, rgba(255, 107, 0, 0.32), transparent 44%),
    radial-gradient(circle at 82% 78%, rgba(124, 58, 237, 0.32), transparent 44%),
    linear-gradient(135deg, rgba(255, 255, 255, 0.07), rgba(255, 255, 255, 0.02));
  border: 1px solid var(--border);
  box-shadow: 0 24px 80px rgba(0, 0, 0, 0.32);
}
.hero h1 {
  font-size: clamp(28px, 4vw, 48px);
  font-weight: 800;
  margin: 0 0 12px 0;
  letter-spacing: -0.035em;
  background: linear-gradient(120deg, #ffffff 18%, #ffb380 50%, #c4a5ff 82%);
  -webkit-background-clip: text;
  background-clip: text;
  -webkit-text-fill-color: transparent;
  line-height: 1.1;
}
.hero .badge {
  display: inline-block !important;
  width: fit-content !important;
  min-width: unset !important;
  padding: 5px 14px;
  border-radius: 999px;
  background: rgba(255, 107, 0, 0.12);
  border: 1px solid rgba(255, 107, 0, 0.32);
  color: #ffb380;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.10em;
  text-transform: uppercase;
  margin-bottom: 10px;
}
.hero p.disclaimer {
  font-size: 13.5px;
  color: var(--text-muted);
  max-width: 900px;
  margin: 0 auto;
  line-height: 1.6;
}
/* ========= Cards ========= */
.card {
  border-radius: var(--radius) !important;
  padding: 22px !important;
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  box-shadow: 0 16px 48px rgba(0, 0, 0, 0.18);
}
/* Right output card: fixed visual box, no page stretching */
.card-output {
  min-height: 520px !important;
  max-height: 72vh !important;
  overflow: hidden !important;
}
/* Only the answer/output box scrolls */
#answer_box {
  min-height: 480px !important;
  max-height: 68vh !important;
  overflow-y: auto !important;
  overflow-x: hidden !important;
  padding: 8px 18px 8px 4px !important;
}
/* Markdown content inside answer box */
#answer_box > div,
#answer_box .prose {
  height: auto !important;
  max-height: none !important;
  overflow: visible !important;
}
#answer_box .prose {
  font-size: 15.5px !important;
  line-height: 1.75 !important;
}
#answer_box h2 {
  font-size: 24px;
  font-weight: 700;
  margin: 4px 0 14px 0;
  color: #ffffff;
}
#answer_box h3 {
  font-size: 18px;
  font-weight: 700;
  margin: 22px 0 10px 0;
  color: #ffb380;
}
#answer_box strong {
  color: #ffffff;
}
#answer_box hr {
  border: none;
  border-top: 1px solid var(--border);
  margin: 22px 0;
}
#answer_box em {
  color: var(--text-muted);
  font-style: italic;
}
#answer_box ul {
  margin: 6px 0 6px 4px;
}
#answer_box li {
  margin: 4px 0;
}
/* Custom scrollbar only inside the answer box */
#answer_box::-webkit-scrollbar {
  width: 10px;
}
#answer_box::-webkit-scrollbar-track {
  background: rgba(255, 255, 255, 0.03);
  border-radius: 6px;
}
#answer_box::-webkit-scrollbar-thumb {
  background: linear-gradient(135deg, var(--accent-1), var(--accent-1-soft));
  border-radius: 6px;
  border: 2px solid rgba(0, 0, 0, 0.2);
}
#answer_box::-webkit-scrollbar-thumb:hover {
  background: var(--accent-1-soft);
}
/* ========= Buttons ========= */
button.primary,
.gr-button-primary,
button[variant="primary"],
button.secondary,
.gr-button-secondary,
button[variant="secondary"] {
  background: linear-gradient(135deg, var(--accent-1), var(--accent-1-soft)) !important;
  border: none !important;
  border-radius: var(--radius-sm) !important;
  font-weight: 700 !important;
  letter-spacing: 0.02em !important;
  color: white !important;
  white-space: nowrap !important;
  padding: 12px 16px !important;
  min-height: 48px !important;
  font-size: 15px !important;
  box-shadow: 0 6px 18px rgba(255, 107, 0, 0.32);
  transition: transform 0.15s ease, box-shadow 0.15s ease, filter 0.15s ease;
}
button.primary:hover,
button.secondary:hover {
  transform: translateY(-1px);
  box-shadow: 0 10px 26px rgba(255, 107, 0, 0.42);
}
button.secondary,
.gr-button-secondary,
button[variant="secondary"] {
  filter: brightness(0.92);
}
button.secondary:hover {
  filter: brightness(1.0);
}
/* ========= Inputs ========= */
textarea,
input[type="text"] {
  font-size: 15px !important;
  border-radius: var(--radius-sm) !important;
  background: rgba(255, 255, 255, 0.03) !important;
  border: 1px solid var(--border) !important;
}
textarea:focus,
input[type="text"]:focus {
  border-color: rgba(255, 107, 0, 0.55) !important;
  box-shadow: 0 0 0 3px rgba(255, 107, 0, 0.16) !important;
}
/* ========= Examples block ========= */
.examples-block {
  margin-top: 14px;
  padding: 14px 16px;
  background: rgba(255, 255, 255, 0.03);
  border-radius: var(--radius-sm);
  border: 1px dashed var(--border);
  font-size: 13.5px;
  color: var(--text-muted);
  line-height: 1.85;
}
.examples-block strong {
  color: var(--text-primary);
  display: block;
  margin-bottom: 6px;
  font-size: 12px;
  letter-spacing: 0.06em;
  text-transform: uppercase;
}
/* ========= File upload ========= */
.file-preview,
.gr-file {
  border-radius: var(--radius-sm) !important;
}
/* Hide Gradio default footer */
footer {
  display: none !important;
}
"""

WELCOME_MARKDOWN = """### 👋 Welcome
Upload a contract on the left, then either:
- **Answer Question** — ask anything about the uploaded contract and get an evidence-grounded reply
- **Summarize** — get a structured overview of the standard clauses
**Supported formats:** PDF, TXT
"""

with gr.Blocks(title=APP_TITLE, css=CUSTOM_CSS) as demo:
    gr.HTML("""
    <div class="hero">
        <div class="badge">RAG</div>
        <h1>Contract Intelligence Assistant</h1>
        <p class="disclaimer">
            AI-generated answers may miss context or interpret clauses imperfectly.
            Always review the original contract and consult a qualified professional for legal advice.
        </p>
    </div>
    """)

    with gr.Row(equal_height=False, elem_classes=["workspace"]):
        with gr.Column(scale=4, elem_classes=["card"]):
            file_input = gr.File(
                label="Upload Contract (PDF or TXT)",
                file_types=[".pdf", ".txt"],
                type="filepath",
                height=180,
            )

            question_input = gr.Textbox(
                label="Ask a Question",
                placeholder="e.g. What are the payment terms?",
                lines=4,
            )

            with gr.Row():
                answer_button = gr.Button("🔍 Answer Question", variant="primary", size="lg")
                summarize_button = gr.Button("📋 Summarize", variant="secondary", size="lg")

            gr.HTML("""
            <div class="examples-block">
                <strong>💡 Example questions</strong>
                • What are the payment terms?<br>
                • What is the termination clause?<br>
                • Does the contract mention confidentiality?<br>
                • What law governs this agreement?<br>
                • What are the late payment penalties?<br>
                • What is the term and renewal policy?<br>
                • Who are the parties to this agreement?
            </div>
            """)

        with gr.Column(scale=8, elem_classes=["card", "card-output"]):
            answer_output = gr.Markdown(
                value=WELCOME_MARKDOWN,
                elem_id="answer_box",
            )

    answer_button.click(
        fn=answer_question,
        inputs=[file_input, question_input],
        outputs=answer_output,
    )
    summarize_button.click(
        fn=summarize_contract,
        inputs=[file_input],
        outputs=answer_output,
    )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        ssr_mode=False,
        show_error=True,
    )