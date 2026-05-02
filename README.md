---
title: Contract Intelligence RAG
emoji: 📄
colorFrom: yellow
colorTo: purple
sdk: gradio
sdk_version: 5.49.1
python_version: "3.10"
app_file: app.py
pinned: false
license: mit
short_description: RAG system for contract Q&A and summarization
---

# Contract Intelligence Assistant

A Gradio-based Retrieval-Augmented Generation (RAG) assistant for user-uploaded contract PDF/TXT files.

## Features

- Upload a contract PDF or TXT file
- Extract and clean contract text with PyMuPDF / plain text reading
- Clause-aware chunking with heading detection and merge pass
- Hybrid retrieval using BM25 + FAISS semantic search
- Cross-encoder reranking
- Grounded answer generation with Llama 3.1 8B Instant via Groq on Hugging Face Spaces
- Local development support using Ollama
- No third-party contract dataset included in the deployed app

## Data Notice

This demo does not include, host, or redistribute third-party contract datasets. Users upload their own contract PDF/TXT files for analysis.

Uploaded files are processed during the active session for retrieval-based question answering and summarization.

## Legal Disclaimer

This tool is for document review, information retrieval, and summarization only. It is not legal advice. AI-generated answers may miss context or interpret clauses imperfectly. Always review the original contract and consult a qualified professional for legal guidance.

## Evaluation Results

The system was evaluated using a 1,000-question retrieval benchmark.

| Metric | Result |
|---|---:|
| Recall@5 | 90.8% |
| MRR | 0.7345 |
| Hard-negative refusal accuracy | 100% |
| Hard-negative test size | 50 questions |

## Run locally

```bash
pip install -r requirements.txt
ollama pull llama3.1:8b
python app.py
```

## Hugging Face Space Setup

Add this Space secret:

```text
GROQ_API_KEY=your_groq_api_key_here
```

Do not hardcode API keys in the source code.

## Live Demo

A live version of this Contract Intelligence RAG system is deployed on Hugging Face Spaces:

https://mohammad-el-majzoub-contract-intelligence-rag.hf.space