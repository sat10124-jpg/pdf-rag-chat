# PDF RAG Chat

The purpose of this project was to build a chat application that could answer questions about a PDF instead of relying only on what a language model already knows. I wanted to understand how the entire retrieval-augmented generation pipeline works, from breaking down the document to retrieving relevant pieces of information and passing them to a local LLM.

## How it works

1. FastAPI receives the PDF and PyMuPDF extracts the text.
2. The text is divided into 500-character chunks, which are converted into embeddings using ChromaDB's built-in embedding function.
3. Each uploaded document gets its own collection. When a user asks a question, ChromaDB retrieves the most relevant chunks.
4. Ollama generates an answer using the retrieved context, or is instructed to say that it does not know if the document does not support an answer.

## How to run it

Install Python 3.10–3.12 and [Ollama](https://ollama.com). The first run may download an embedding model.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
ollama pull llama3.2:1b
uvicorn main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000, select a PDF, upload it, and ask a question.

## What I am working on

The current version supports text-based PDFs up to 10 MB and 300 pages. It does not support OCR, citations to individual pages, authentication, or a deployed multi-user environment. ChromaDB stores indexed text locally until its collections are removed. Document isolation is through unique collection IDs, not user authentication. This is a local prototype; do not expose it to the internet or use it with confidential PDFs. The language model can still provide an incorrect answer.

## Tests

```bash
python -m unittest discover -s tests
```

These tests check upload validation. End-to-end retrieval requires ChromaDB and a running Ollama model.
