"""Pydantic v2 domain models for documents, retrieval results, answers, and evaluation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

RetrievalMode = Literal["bm25", "dense", "hybrid"]


class Document(BaseModel):
    """A source document ingested into the index."""

    doc_id: str
    title: str
    source_path: str
    content: str
    content_hash: str


class Chunk(BaseModel):
    """A heading-aware slice of a source document with line provenance."""

    chunk_id: str
    doc_id: str
    title: str
    source_path: str
    section_path: str
    text: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    chunk_index: int = Field(ge=0)


class RetrievedChunk(BaseModel):
    """A candidate chunk returned by a retriever with component scores."""

    chunk: Chunk
    score: float
    bm25_score: float = 0.0
    dense_score: float = 0.0
    bm25_rank: int | None = None
    dense_rank: int | None = None


class Citation(BaseModel):
    """Verified citation referencing a retrieved chunk."""

    chunk_id: str
    doc_id: str
    source_path: str
    section_path: str
    start_line: int
    end_line: int
    quote: str


class DraftAnswer(BaseModel):
    """Unverified answer payload produced by a generator."""

    answer: str
    cited_chunk_ids: list[str] = Field(default_factory=list)


class AnswerResponse(BaseModel):
    """Verified API/CLI answer payload with grounding metrics and abstention signals."""

    query: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    dropped_citation_ids: list[str] = Field(default_factory=list)
    grounding_ratio: float = Field(ge=0.0, le=1.0)
    abstained: bool = False
    abstention_reason: str | None = None
    retrieval_mode: RetrievalMode
    used_mmr: bool = False
    top_score: float = 0.0
    latency_ms: float = 0.0


class EvalCase(BaseModel):
    """Single golden evaluation question loaded from JSONL."""

    case_id: str
    query: str
    expected_doc_ids: list[str] = Field(default_factory=list)
    expected_keywords: list[str] = Field(default_factory=list)
    unanswerable: bool = False
    category: str = "general"


class StrategyMetrics(BaseModel):
    """Aggregated retrieval, grounding, abstention, and latency metrics for one strategy."""

    strategy: str
    mode: RetrievalMode
    use_mmr: bool
    num_cases: int
    num_answerable: int
    num_unanswerable: int
    recall_at_3: float
    recall_at_5: float
    mrr_at_5: float
    ndcg_at_5: float
    grounding_rate: float
    abstention_accuracy: float
    p50_latency_ms: float
    p95_latency_ms: float


class EvalReport(BaseModel):
    """Full comparison report across multiple retrieval strategies."""

    corpus_docs: int
    corpus_chunks: int
    embedding_provider: str
    embedding_dim: int
    top_k: int
    strategies: list[StrategyMetrics]
