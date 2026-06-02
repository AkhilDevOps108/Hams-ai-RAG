# HamsAI RAG Backend

FastAPI backend for HamsAI Arabic-English cross-lingual PDF search. It provides ingestion, local indexing, Quick Search, Smart AI Search, and Interactive AI Search over the same Knowledge Bank.

## Modes

- Quick Search: keyword/BM25 search through Whoosh and cached lexical matching. No LLM and no embedding call.
- Smart AI Search: hybrid retrieval using BM25 plus dense embeddings, then grounded generation with citations.
- Interactive AI Search: session-based conversational RAG with local query rewriting by default, citations, follow-ups, and the same retrieval/generation backbone.

## Current Demo Defaults

The current demo is tuned for a laptop frontend plus remote services:

- `LLM_PROVIDER=tnsa`
- `LLM_MODEL=NGen-4.1`
- `ENABLE_DENSE_RETRIEVAL=1`
- `rerank_top_k=0`, so reranking is skipped
- `top_k=3` from the frontend for Smart/Interactive
- `MAX_CONTEXT_CHARS=1800`
- `MAX_GENERATION_TOKENS=180`
- `RETRIEVAL_POOL_SIZE=8`

This makes demos lighter because the API-key NGen provider can be slow. For final deployment, switch to `LLM_PROVIDER=vllm` and a self-hosted EC2/GPU vLLM endpoint.

## Retrieval Flow

```text
PDF ingest
  -> text extraction and repair
  -> chunks
  -> embedding service
  -> FAISS/vector index
  -> Whoosh keyword index

Quick Search
  -> lexical search only

Smart/Interactive
  -> query normalization and static bilingual expansion
  -> BM25/keyword candidates
  -> dense embedding candidates
  -> RRF merge
  -> optional reranker, currently skipped
  -> grounded LLM answer
```

For example, `دي بي سكان` is expanded with English hints such as `DBSCAN`, `density based clustering`, `headers`, `footers`, and `bounding boxes`, so it can retrieve English chunks even when the PDF text is not Arabic.

## Environment

Copy the template:

```powershell
Copy-Item .env.example .env
```

Current demo provider:

```env
REQUEST_TIMEOUT=180
LLM_PROVIDER=tnsa
TNSA_BASE_URL=https://api.tnsaai.com
TNSA_API_KEY=
LLM_BASE_URL=
LLM_MODEL=NGen-4.1
```

Final self-hosted provider:

```env
LLM_PROVIDER=vllm
LLM_BASE_URL=http://YOUR_NGEN_EC2_IP:8000/v1
LLM_MODEL=NGen-4OW-4B-Thinking
```

Embedding service:

```env
EMBED_BASE_URL=http://YOUR_EMBED_EC2_IP:8001
EMBED_MODEL=Akhil109/bge-m3-enterprise
```

Retrieval/generation knobs:

```env
ENABLE_DENSE_RETRIEVAL=1
ENABLE_LLM_QUERY_EXPANSION=0
ENABLE_LLM_REWRITE=0
ENABLE_FOLLOWUP_GENERATION=1
RETRIEVAL_POOL_SIZE=8
MAX_CONTEXT_CHARS=1800
MAX_GENERATION_TOKENS=180
GENERATION_TIMEOUT_SECONDS=180
```

Reranker is currently skipped by requests that send `rerank_top_k=0`. To enable it later, run a reranker service and send a positive `rerank_top_k`.

Never commit real API keys. Rotate any key exposed in local transcripts, screenshots, or shared files.

## Embedding Endpoint Shapes

The backend accepts these embedding server shapes:

- `POST /embeddings`
- `POST /v1/embeddings`
- `POST /embed`

The simple `/embed` endpoint should accept:

```json
{"text": "query text"}
```

and return:

```json
{"embedding": [0.1, 0.2]}
```

After changing the embedding model or endpoint, rebuild the collection index so stored chunk vectors match the new embedding space.

## Run

```powershell
cd backend-vllm-rag
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-faiss.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8080
```

If FAISS is unavailable, skip `requirements-faiss.txt`; the backend falls back to NumPy vector search.

## API Examples

Health:

```powershell
curl.exe http://localhost:8080/health
```

Upload PDF:

```powershell
curl.exe -X POST http://localhost:8080/v1/ingest/upload `
  -F "collection=hamsai" `
  -F "file=@C:\path\to\file.pdf"
```

Ingest by path:

```powershell
curl.exe -X POST http://localhost:8080/v1/ingest/pdf `
  -H "Content-Type: application/json" `
  -d "{\"path\":\"C:\\path\\to\\file.pdf\",\"collection\":\"hamsai\"}"
```

Quick Search:

```powershell
curl.exe -X POST http://localhost:8080/v1/search/quick `
  -H "Content-Type: application/json" `
  -d "{\"collection\":\"hamsai\",\"query\":\"DBSCAN\",\"top_k\":5}"
```

Retrieval only, no LLM:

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

Clear session:

```powershell
curl.exe -X DELETE http://localhost:8080/v1/rag/interactive/session1
```

## Timing

The API returns `latency_ms` for each mode.

- Quick Search: preprocessing, search, total.
- Smart AI Search: retrieval, rerank, time_to_first_token, generation_total, total.
- Interactive AI Search: query_rewrite, retrieval, rerank, time_to_first_token, generation_total, total.

`time_to_first_token` is approximated because the current response path is non-streaming. The frontend shows retrieval, generation, and total timing separately.

Measured locally with the current remote embedding service, the embedding API call is about 1.6-1.7 seconds and local vector search is usually under a few milliseconds. API-key LLM generation can be much slower.

## Evaluation

```powershell
.\.venv\Scripts\python.exe scripts\eval_crosslingual.py --pass-at 5
```

Additional benchmark scripts live in `benchmarks/`.

## Notes

- Quick Search remains a real keyword engine path and does not use embeddings.
- Smart/Interactive use dense retrieval by default.
- Reranking is optional and currently skipped for demo speed.
- Use a self-hosted vLLM endpoint for final submission instead of the API-key provider.
