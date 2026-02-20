

# 🤖 RAG Gemini Assistant: Document Intelligence System

A professional **Retrieval-Augmented Generation (RAG)** application built with FastAPI and Google Gemini. This tool allows you to upload personal documents (PDF, Word, TXT) and have a grounded conversation with them.

---

## 🌟 Project Overview

This project implements a standard AI pipeline to solve "hallucination" problems in Large Language Models. By providing specific document context to Gemini, the assistant ensures that answers are accurate, verifiable, and restricted to your private data.

### 🧠 How It Works (Step-by-Step)
1.  **Ingestion:** Files are read and cleaned (`app/loaders.py`).
2.  **Chunking:** Large texts are split into 900-character snippets to fit AI memory limits (`app/ingest.py`).
3.  **Embedding:** Text snippets are converted into high-dimensional vectors (768 numbers) using Gemini's embedding model (`app/rag.py`).
4.  **Indexing:** Vectors are stored in a **FAISS** database for ultra-fast similarity searching (`app/db.py`).
5.  **Retrieval:** When you ask a question, the system finds the top 5 most relevant document chunks.
6.  **Generation:** Gemini writes an answer using those 5 chunks as a "cheat sheet" (`main.py`).

---

## 🛠️ Technical Stack

| Component | Technology |
| :--- | :--- |
| **Language** | Python 3.10+ |
| **Framework** | FastAPI |
| **AI Models** | Google Gemini 2.5 Flash & Gemini Embedding 001 |
| **Vector DB** | FAISS (Facebook AI Similarity Search) |
| **Frontend** | HTML5 / CSS3 / JavaScript (Marked.js for Markdown) |

---

## 🚀 Installation & Setup

### 1. Prerequisites
Ensure you have an [API Key from Google AI Studio](https://aistudio.google.com/).

### 2. Install Dependencies
```bash
pip install fastapi uvicorn pypdf python-docx google-genai faiss-cpu numpy python-dotenv
```
### 3. Start Server:
```bash
.venv/Scripts/Activate.ps1
uvicorn app.main:app --reload --port 8000