# HamsAI RAG Frontend

React + Vite UI for the HamsAI Arabic-English cross-lingual RAG backend.

## Modes

- Upload PDF: upload and index PDFs into a collection.
- Quick Search: keyword/BM25 search with Arabic normalization and highlighted snippets.
- Smart AI Search: full RAG answer with sources and citations.
- Interactive AI Search: chat-style RAG with session memory, rewritten standalone queries, follow-up suggestions, and clear-chat support.

## Run Locally

```bash
cd frontend
npm install
npm run dev
```

Open:

```text
http://localhost:5173
```

## Configuration

The frontend calls the backend API from:

```env
VITE_API_BASE=http://localhost:8080
```

Change `frontend/.env` if the backend is running somewhere else.

## Docker

The root backend Compose file can build and serve the frontend:

```bash
cd backend-vllm-rag
docker compose up --build
```

The UI is served at:

```text
http://localhost:5173
```
