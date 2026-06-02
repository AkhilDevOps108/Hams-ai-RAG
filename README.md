# HamsAI Arabic-English Cross-Lingual RAG

HamsAI RAG is a working Arabic-English retrieval augmented generation system for PDF documents. It includes a FastAPI backend, a React frontend, PDF upload, local vector/keyword indexing, Quick Search, Smart AI Search, and Interactive AI Search with session memory and citations.

The final submission path uses open-source/self-hosted model services:

- Generator LLM: `NGen-4OW-4B-Thinking`, served from a GPU VM through vLLM's OpenAI-compatible API.
- Embedding model: fine-tuned `Akhil109/bge-m3-enterprise`, published on Hugging Face at <https://huggingface.co/Akhil109/bge-m3-enterprise>.
- Reranker: optional local/self-hosted reranker. If it is unavailable, the backend still runs hybrid dense + keyword retrieval.
- Vector and keyword storage: local self-hosted files under `backend-vllm-rag/data/indexes`, plus Whoosh BM25 indexes.

The embedding training notebook is available here:

<https://colab.research.google.com/drive/1zlQeCn5lDH2DuLu9XgojcjA_yneO7G7f?usp=sharing>

## What It Achieves

- Arabic -> Arabic retrieval and answering.
- English -> English retrieval and answering.
- Arabic query -> English document retrieval and answer generation.
- English query -> Arabic document retrieval and answer generation.
- Mixed Arabic/English and code-switched queries.
- PDF upload from the UI.
- Quick Search with exact keyword matching, Arabic normalization, and highlighted snippets.
- Smart AI Search with hybrid retrieval, citations, and structured grounded answers.
- Interactive AI Search with session memory, standalone query rewriting, citations, follow-up suggestions, and a clear-chat action.
- Local persisted indexes that can be deleted and rebuilt per collection.

## Current Limitations

- Latency is higher than a hosted commercial API because the system calls self-hosted services over external infrastructure. In local testing, Smart/Interactive RAG can take roughly 30-55 seconds depending on the GPU/CPU VM, network distance, model load, and answer length.
- Quick Search is CPU-only and fast because it uses the local keyword index.
- Smart/Interactive Search quality depends heavily on the indexed PDF quality. Some Arabic PDFs extract text in visually reversed or noisy order; the backend includes Arabic normalization and repair logic, but very noisy PDF extraction can still reduce retrieval accuracy.
- Docker support is provided, but the system was primarily tested without Docker on the laptop because of local hardware/driver limitations. Docker can run the API and frontend, and can also run local GPU model servers when NVIDIA Docker is available.
- The generator endpoint must be a real self-hosted open-source endpoint for final submission. Hosted paid/cloud APIs should not be used as the main generator/retriever/reranker.

## Repository Layout

```text
backend-vllm-rag/
  app/                   FastAPI RAG backend
  benchmarks/            Cross-lingual retrieval cases
  data/indexes/          Local vector + keyword indexes
  data/uploads/          Uploaded PDFs
  docs/screenshots/      UI test screenshots
  scripts/               Evaluation and helper scripts
  Dockerfile.api         Backend API container
  docker-compose.yml     API, frontend, and optional local model services
  .env.example           Self-hosted model endpoint template

frontend/
  src/                   React + Vite UI
  Dockerfile             Static frontend container
  .env                   Frontend API base URL
```

## Architecture

```text
PDF upload / PDF path
        |
        v
PDF text extraction + Arabic/English normalization
        |
        v
Chunking
        |
        +--> Fine-tuned multilingual embeddings -> local vector index
        |
        +--> Whoosh BM25 keyword index

Question
        |
        v
Language detection + bilingual query expansion
        |
        v
Hybrid retrieval: dense vectors + BM25
        |
        v
Optional reranking
        |
        v
Self-hosted NGen LLM
        |
        v
Structured answer + citations + follow-up questions
```

## Environment

Copy the backend template:

```powershell
cd backend-vllm-rag
Copy-Item .env.example .env
```

Edit `backend-vllm-rag/.env`:

```env
RAG_API_PORT=8080
REQUEST_TIMEOUT=120
MOCK_SERVICES=0
VITE_API_BASE=http://localhost:8080

LLM_PROVIDER=vllm
LLM_BASE_URL=http://YOUR_NGEN_GPU_VM_IP:8000/v1
LLM_MODEL=NGen-4OW-4B-Thinking
LLM_PORT=8000

EMBED_BASE_URL=http://YOUR_EMBEDDING_VM_IP:8001
EMBED_MODEL=Akhil109/bge-m3-enterprise
EMBED_PORT=8001

RERANK_BASE_URL=http://localhost:8002
RERANK_MODEL=BAAI/bge-reranker-v2-m3

HF_TOKEN=
```

`LLM_PROVIDER=vllm` means the backend calls an OpenAI-compatible vLLM server. The actual model is still the Hugging Face/open-source `NGen-4OW-4B-Thinking` model.

The embedding service can expose either:

- OpenAI-compatible `POST /embeddings`
- Simple `POST /embed` with `{"text": "..."}` and response `{"embedding": [...], "dimension": 1024}`

After changing the embedding model, delete and rebuild `backend-vllm-rag/data/indexes/<collection>` because old vectors belong to the previous embedding space.

## Run Without Docker

This is the path used for the laptop tests.

Backend:

```powershell
cd backend-vllm-rag
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8080
```

Frontend:

```powershell
cd frontend
npm install
npm run dev
```

Open:

```text
http://localhost:5173
```

The frontend uses `frontend/.env`:

```env
VITE_API_BASE=http://localhost:8080
```

## Run With Docker

Docker can run the API and frontend while using external self-hosted model endpoints from `.env`.

```powershell
cd backend-vllm-rag
Copy-Item .env.example .env
# Edit .env with your real LLM_BASE_URL and EMBED_BASE_URL.
docker compose up --build
```

Open:

```text
Frontend: http://localhost:5173
Backend:  http://localhost:8080/health
```

If you have NVIDIA Docker and want to run local model servers inside Compose, use the optional profile:

```powershell
docker compose --profile local-gpu up --build
```

This profile starts vLLM containers for the generator and embedding service. It requires a CUDA-capable GPU, NVIDIA drivers, and the NVIDIA container runtime.

## API Examples

Upload a PDF from the UI, or ingest by path:

```powershell
curl.exe -X POST http://localhost:8080/v1/ingest/pdf `
  -H "Content-Type: application/json" `
  -d "{\"path\":\"C:\\path\\to\\document.pdf\",\"collection\":\"hamsai\"}"
```

Quick Search:

```powershell
curl.exe -X POST http://localhost:8080/v1/search/quick `
  -H "Content-Type: application/json" `
  -d "{\"collection\":\"hamsai\",\"query\":\"prompt injection\",\"top_k\":5}"
```

Smart AI Search:

```powershell
curl.exe -X POST http://localhost:8080/v1/rag/query `
  -H "Content-Type: application/json" `
  -d "{\"collection\":\"hamsai\",\"question\":\"حقن الأوامر what is this?\",\"top_k\":8,\"rerank_top_k\":4}"
```

Interactive AI Search:

```powershell
curl.exe -X POST http://localhost:8080/v1/rag/interactive `
  -H "Content-Type: application/json" `
  -d "{\"collection\":\"hamsai\",\"session_id\":\"session1\",\"message\":\"دي بي سكان what is this?\",\"top_k\":8,\"rerank_top_k\":4}"
```

Clear an interactive session:

```powershell
curl.exe -X DELETE http://localhost:8080/v1/rag/interactive/session1
```

## Frontend Modes

- Upload PDF: uploads and indexes PDFs into the selected collection.
- Quick Search: low-latency BM25 keyword search with Arabic normalization and highlighted snippets.
- Smart AI Search: full RAG answer from hybrid retrieval and the self-hosted LLM.
- Interactive AI Search: chat-style RAG with session memory, query rewriting, citations, and follow-up suggestions.

## Evaluation

Run the cross-lingual retrieval benchmark after indexing the required PDFs:

```powershell
cd backend-vllm-rag
.\.venv\Scripts\python.exe scripts\eval_crosslingual.py --pass-at 5
```

The benchmark cases live in:

```text
backend-vllm-rag/benchmarks/crosslingual_cases.json
```

One verified run after indexing the demo PDFs produced:

```json
{
  "cases": 4,
  "recall_at_5": 1.0,
  "mrr": 1.0
}
```

For final grading, rebuild the index with the final Arabic and English PDFs, then report Recall@5 and MRR again.

## Screenshots

Quick Search with Arabic keyword highlighting:

![Arabic keyword search](backend-vllm-rag/docs/screenshots/arabic-keyword-search.jpg)

Smart AI Search answering an Arabic keyword from an Arabic PDF:

![Arabic keyword Smart AI Search](backend-vllm-rag/docs/screenshots/arabic-keyword-smart-ai-search.jpg)

Arabic query retrieving an English PDF answer:

![Arabic query English answer](backend-vllm-rag/docs/screenshots/arabic-query-english-answer.jpg)

Interactive AI Search retrieving English PDF context from an Arabic word/query:

![Arabic word English retrieval interactive](backend-vllm-rag/docs/screenshots/arabic-word-english-retrieval-interactive.jpg)

Interactive chat UI with memory and follow-ups:

![Interactive search normal](backend-vllm-rag/docs/screenshots/interactive-search-normal.jpg)

PDF source verification for the same Arabic term:

![PDF search same word](backend-vllm-rag/docs/screenshots/pdf-search-same-word.jpg)

Quick Search English/Arabic mixed retrieval:

![Quick search](backend-vllm-rag/docs/screenshots/quick-search.jpg)

Smart AI Search grounded answer:

![Smart AI Search](backend-vllm-rag/docs/screenshots/smart-ai-search.jpg)

## Module READMEs

The root README is the canonical project README for the main GitHub view. The module READMEs are kept for focused setup notes:

- [Backend README](backend-vllm-rag/README.md)
- [Frontend README](frontend/README.md)

## Notes For Reviewers

- No hosted vector database is required.
- No hosted commercial generator is required for final execution.
- The system can be run with external self-hosted EC2/VM endpoints for LLM and embeddings, which is still self-hosted infrastructure.
- `MOCK_SERVICES=1` exists only for API smoke testing. Do not use mock mode for final quality evaluation.
- If Docker is unavailable on the laptop, run the backend and frontend directly and point `.env` to the self-hosted model endpoints.
