from __future__ import annotations

from pydantic import BaseModel, Field


class IngestPdfRequest(BaseModel):
    path: str = Field(..., description="Absolute PDF path on host or mounted container path.")
    collection: str = "default"
    chunk_chars: int = 1600
    chunk_overlap: int = 240


class IngestResponse(BaseModel):
    collection: str
    chunks: int
    index_path: str


class QueryRequest(BaseModel):
    question: str
    collection: str = "default"
    top_k: int = 3
    rerank_top_k: int = 0
    temperature: float = 0.2
    max_tokens: int = 180


class SourceChunk(BaseModel):
    id: int
    source: str
    page: int
    score: float
    text: str


class Citation(BaseModel):
    id: int
    doc_id: str
    chunk_id: str
    page: int
    relevance: float
    snippet: str


class QueryResponse(BaseModel):
    mode: str = "smart_ai_search"
    query: str
    language_detected: str
    answer: str
    citations: list[Citation] = []
    latency_ms: dict[str, float] = {}
    sources: list[SourceChunk]


class SearchRequest(BaseModel):
    query: str
    collection: str = "default"
    top_k: int = 5
    rerank_top_k: int = 0


class SearchResponse(BaseModel):
    chunks: list[SourceChunk]


class QuickSearchRequest(BaseModel):
    query: str
    collection: str = "default"
    top_k: int = 10


class QuickSearchResult(BaseModel):
    doc_id: str
    chunk_id: str
    title: str = ""
    snippet: str
    score: float
    source: str
    page: int


class QuickSearchResponse(BaseModel):
    mode: str = "quick_search"
    query: str
    language_detected: str
    results: list[QuickSearchResult]
    latency_ms: dict[str, float] = {}


class SessionMessage(BaseModel):
    role: str
    text: str


class InteractiveRequest(BaseModel):
    session_id: str
    user_message: str
    collection: str = "default"
    top_k: int = 3
    rerank_top_k: int = 0


class FollowUpQuestion(BaseModel):
    question: str


class InteractiveResponse(BaseModel):
    mode: str = "interactive"
    session_id: str
    turn: int
    query: str
    rewritten_query: str
    language_detected: str
    answer: str
    citations: list[Citation] = []
    sources: list[SourceChunk]
    followups: list[FollowUpQuestion] = []
    suggested_followups: list[str] = []
    session_history: list[SessionMessage] = []
    latency_ms: dict[str, float] = {}
