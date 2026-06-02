# HamsAI Arabic-English Cross-Lingual RAG

HamsAI RAG is a FastAPI + React system for PDF search over a shared Knowledge Bank. It supports three modes:

- Quick Search: local keyword/BM25 search with no LLM.
- Smart AI Search: hybrid dense + keyword retrieval, grounded answer generation, citations, and timing breakdown.
- Interactive AI Search: multi-turn conversational RAG with session memory, query rewriting, citations, follow-ups, and timing breakdown.

The system stores indexes locally under `backend-vllm-rag/data/indexes`: FAISS/NumPy vectors for dense retrieval and Whoosh indexes for lexical search.

## Current Demo Configuration

The current laptop/demo setup uses:

- Generator: API-key NGen provider with `LLM_PROVIDER=tnsa` and `LLM_MODEL=NGen-4.1`.
- Embeddings: fine-tuned bilingual/multilingual `Akhil109/bge-m3-enterprise` served from `EMBED_BASE_URL`.
- Reranker: skipped for now with `rerank_top_k=0` to avoid extra latency.
- Dense retrieval: enabled with `ENABLE_DENSE_RETRIEVAL=1`.
- Smart/Interactive UI: sends only `top_k=3` chunks to the LLM for a faster demo.
- Context budget: `MAX_CONTEXT_CHARS=1800`.
- Generation budget: `MAX_GENERATION_TOKENS=180`.

The API-key generator is much slower than the final target. In current tests:

- Embedding API call: about 1.6-1.7 seconds.
- Local FAISS/vector search: usually under a few milliseconds.
- Quick Search server-side keyword search: about 60 ms after warmup.
- API-key LLM generation: can take tens of seconds or more.

For final assessment, switch the generator to a self-hosted open-source vLLM endpoint on EC2/GPU.

## Final Target Configuration

Final/self-hosted mode should use:

- Generator: `NGen-4OW-4B-Thinking` or another open-source bilingual/multilingual LLM served with vLLM.
- Embeddings: fine-tuned bilingual/multilingual encoder, currently `Akhil109/bge-m3-enterprise`.
- Optional reranker: `BAAI/bge-reranker-v2-m3` or another open-source multilingual reranker.
- Vector store: local FAISS.
- Keyword engine: local Whoosh BM25.

Switch `.env` to vLLM like this:

```env
LLM_PROVIDER=vllm
LLM_BASE_URL=http://YOUR_NGEN_EC2_IP:8000/v1
LLM_MODEL=NGen-4OW-4B-Thinking
```

## Repository Layout

```text
backend-vllm-rag/
  app/                   FastAPI backend
  benchmarks/            Retrieval and latency benchmark scripts
  data/indexes/          Local vector + keyword indexes
  data/uploads/          Uploaded PDFs
  docs/screenshots/      Demo screenshots
  scripts/               Helper scripts
  Dockerfile             Backend API container
  docker-compose.yml     API/frontend/local GPU compose setup
  .env.example           Environment template

frontend/
  src/                   React + Vite UI
  Dockerfile             Static frontend container
```

## Architecture

```text
PDF upload / ingest
        |
        v
PDF extraction + text repair + chunking
        |
        +--> embedding service -> FAISS/vector index
        |
        +--> Whoosh BM25 keyword index

Quick Search
        |
        v
Whoosh/cached lexical search only, no LLM

Smart AI Search
        |
        v
Arabic/English normalization + static bilingual expansion
        |
        v
Hybrid retrieval: BM25 + dense embeddings
        |
        v
Optional reranker, skipped in current demo
        |
        v
Grounded answer generation + citations

Interactive AI Search
        |
        v
Local query rewrite by default + same retrieval/generation backbone
```

## Arabic-English Retrieval

Smart AI Search can retrieve English chunks from Arabic or transliterated Arabic queries.

Example: `دي بي سكان` is expanded locally into English retrieval terms such as:

```text
DBSCAN density based clustering headers footers bounding boxes
```

This helps when the PDF chunks are English but the user asks with Arabic transliteration. The expanded query is embedded, then FAISS compares it against English chunk embeddings.

Quick Search is different: it is keyword-only and does not call embeddings or the LLM.

## Environment

Copy the template:

```powershell
cd backend-vllm-rag
Copy-Item .env.example .env
```

Current demo `.env` shape:

```env
RAG_API_PORT=8080
REQUEST_TIMEOUT=180
MOCK_SERVICES=0
VITE_API_BASE=http://localhost:8080

LLM_PROVIDER=tnsa
TNSA_BASE_URL=https://api.tnsaai.com
TNSA_API_KEY=
LLM_BASE_URL=
LLM_MODEL=NGen-4.1

EMBED_BASE_URL=http://YOUR_EMBED_EC2_IP:8001
EMBED_MODEL=Akhil109/bge-m3-enterprise

RERANK_BASE_URL=http://localhost:8002
RERANK_MODEL=BAAI/bge-reranker-v2-m3

ENABLE_DENSE_RETRIEVAL=1
ENABLE_LLM_QUERY_EXPANSION=0
ENABLE_LLM_REWRITE=0
ENABLE_FOLLOWUP_GENERATION=1
RETRIEVAL_POOL_SIZE=8
MAX_CONTEXT_CHARS=1800
MAX_GENERATION_TOKENS=180
GENERATION_TIMEOUT_SECONDS=180
```

Never commit real API keys. Rotate any key that was shared in local logs or screenshots.

The embedding service can expose either:

- OpenAI-compatible `POST /embeddings` or `POST /v1/embeddings`.
- Simple `POST /embed` with `{"text": "..."}` and response `{"embedding": [...]}`.

After changing the embedding model, delete and rebuild the affected collection index because old vectors belong to the previous embedding space.

## Run Locally

Backend:

```powershell
cd backend-vllm-rag
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-faiss.txt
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

## API Examples

Quick Search:

```powershell
curl.exe -X POST http://localhost:8080/v1/search/quick `
  -H "Content-Type: application/json" `
  -d "{\"collection\":\"hamsai\",\"query\":\"DBSCAN\",\"top_k\":5}"
```

Retrieval-only Smart Search, no LLM:

```powershell
curl.exe -X POST http://localhost:8080/v1/rag/search `
  -H "Content-Type: application/json" `
  -d "{\"collection\":\"hamsai\",\"query\":\"DBSCAN\",\"top_k\":3,\"rerank_top_k\":0}"
```

Smart AI Search:

```powershell
curl.exe -X POST http://localhost:8080/v1/rag/query `
  -H "Content-Type: application/json" `
  -d "{\"collection\":\"hamsai\",\"question\":\"DBSCAN\",\"top_k\":3,\"rerank_top_k\":0}"
```

Interactive AI Search:

```powershell
curl.exe -X POST http://localhost:8080/v1/rag/interactive `
  -H "Content-Type: application/json" `
  -d "{\"collection\":\"hamsai\",\"session_id\":\"session1\",\"user_message\":\"دي بي سكان\",\"top_k\":3,\"rerank_top_k\":0}"
```

Clear an interactive session:

```powershell
curl.exe -X DELETE http://localhost:8080/v1/rag/interactive/session1
```

## Response Contracts

Quick Search returns `mode`, `query`, `language_detected`, `results`, and `latency_ms`.

Smart AI Search returns `mode`, `query`, `language_detected`, `answer`, `citations`, `sources`, and `latency_ms`.

Interactive AI Search returns `mode`, `session_id`, `turn`, `query`, `rewritten_query`, `language_detected`, `answer`, `citations`, `suggested_followups`, `sources`, session history, and `latency_ms`.

`rerank` is `0` when reranking is skipped. `time_to_first_token` is approximated from total generation duration because the current API response is non-streaming. The frontend displays retrieval, generation, and total timing separately.

## Evaluation

Run retrieval evaluation after indexing the final PDFs:

```powershell
cd backend-vllm-rag
.\.venv\Scripts\python.exe scripts\eval_crosslingual.py --pass-at 5
```

Latency helpers live in `backend-vllm-rag/benchmarks/`.

## Notes For Reviewers

- Quick Search uses a real local keyword engine and no LLM.
- Smart/Interactive use dense retrieval by default in demo mode.
- Reranking is supported by code but skipped in the current demo configuration.
- Final assessment should switch from the API-key generator to a self-hosted open-source vLLM endpoint.
- No hosted vector database is required.
- `MOCK_SERVICES=1` is only for smoke testing and should not be used for final quality evaluation.
