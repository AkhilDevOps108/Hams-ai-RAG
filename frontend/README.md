# HamsAI RAG Frontend

React + Vite UI for the HamsAI Arabic-English cross-lingual RAG backend.

## Modes

- Upload PDF: upload and index PDFs into a collection.
- Quick Search: keyword/BM25 search with Arabic normalization and highlighted snippets.
- Smart AI Search: hybrid dense + keyword RAG answer with sources, citations, and separate retrieval/generation/total timing chips.
- Interactive AI Search: chat-style RAG with session memory, rewritten standalone queries, follow-up suggestions, clear-chat support, and visible retrieval/generation timing.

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

## Current Demo Behavior

The frontend currently sends compact demo requests for Smart and Interactive:

```text
top_k=3
rerank_top_k=0
```

This keeps the prompt small for the current API-key NGen provider. The backend still performs dense retrieval when `ENABLE_DENSE_RETRIEVAL=1`.

Smart AI Search displays:

```text
Retrieval | Generation | Total
```

Interactive AI Search displays:

```text
Retrieval | Generation | Round trip
```

The timing values are shown separately so demos can distinguish retrieval speed from slow external generation.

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
