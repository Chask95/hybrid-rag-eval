"""FastAPI HTTP service exposing ingestion, grounded query, stats, and health endpoints."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from hybrid_rag_eval.chunking import MarkdownChunker, compute_content_hash, extract_title
from hybrid_rag_eval.config import Settings
from hybrid_rag_eval.embeddings import build_embedding_provider
from hybrid_rag_eval.generator import AnswerGenerator, build_answer_generator
from hybrid_rag_eval.models import AnswerResponse, Document, RetrievalMode
from hybrid_rag_eval.retrieval import HybridRetriever
from hybrid_rag_eval.store import SQLiteVectorStore
from hybrid_rag_eval.verifier import CitationVerifier


class IngestRequest(BaseModel):
    """Ingest either a directory path on disk or inline Markdown content."""

    directory: str | None = None
    doc_id: str | None = Field(default=None, max_length=128)
    content: str | None = None
    source_path: str | None = None


class QueryRequest(BaseModel):
    """Request body for `/query`."""

    query: str = Field(min_length=2, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: RetrievalMode = "hybrid"
    use_mmr: bool = False


def create_app(
    settings: Settings | None = None,
    store: SQLiteVectorStore | None = None,
    generator: AnswerGenerator | None = None,
    allowed_ingest_root: Path | None = None,
) -> FastAPI:
    """Create a configured FastAPI application with injectable store and generator."""
    cfg = settings or Settings()
    ingest_root = (
        allowed_ingest_root or (Path(cfg.ingest_root) if cfg.ingest_root else Path.cwd())
    ).resolve()
    active_store = store or SQLiteVectorStore(cfg.rag_db_path, build_embedding_provider(cfg))
    active_chunker = MarkdownChunker()
    active_retriever = HybridRetriever(
        store=active_store,
        rrf_k=cfg.rrf_k,
        dense_weight=cfg.dense_weight,
        mmr_lambda=cfg.mmr_lambda,
    )
    active_generator = generator or build_answer_generator(cfg)
    active_verifier = CitationVerifier(
        min_retrieval_score=cfg.min_retrieval_score,
        min_grounding_ratio=cfg.min_grounding_ratio,
    )

    app = FastAPI(
        title="hybrid-rag-eval",
        version="0.1.0",
        description="Hybrid BM25 + dense vector RAG API with citation grounding verification.",
    )

    @app.get("/health")
    def health() -> dict[str, object]:
        return {"status": "ok", "index": active_store.stats()}

    @app.get("/stats")
    def stats() -> dict[str, object]:
        return active_store.stats()

    @app.post("/ingest")
    def ingest(payload: IngestRequest) -> dict[str, object]:
        if payload.directory:
            raw_dir = Path(payload.directory)
            target = (raw_dir if raw_dir.is_absolute() else ingest_root / raw_dir).resolve()
            if not target.is_relative_to(ingest_root):
                raise HTTPException(
                    status_code=403,
                    detail="Directory path escapes allowed ingest root.",
                )
            try:
                summary = active_store.ingest_directory(target, active_chunker)
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            return summary

        if payload.doc_id and payload.content is not None:
            if len(payload.content) > cfg.max_content_chars:
                raise HTTPException(
                    status_code=413,
                    detail=(
                        f"Content length ({len(payload.content)}) exceeds limit "
                        f"({cfg.max_content_chars})."
                    ),
                )
            doc = Document(
                doc_id=payload.doc_id,
                title=extract_title(payload.content, fallback=payload.doc_id),
                source_path=payload.source_path or f"{payload.doc_id}.md",
                content=payload.content,
                content_hash=compute_content_hash(payload.content),
            )
            updated, count = active_store.upsert_document(doc, active_chunker)
            return {
                "doc_id": doc.doc_id,
                "updated": updated,
                "chunks_indexed": count,
            }

        raise HTTPException(
            status_code=400,
            detail="Provide either `directory` or both `doc_id` and `content`.",
        )

    @app.post("/query", response_model=AnswerResponse)
    def query(payload: QueryRequest) -> AnswerResponse:
        t0 = time.perf_counter()
        contexts = active_retriever.retrieve(
            query=payload.query,
            top_k=payload.top_k,
            mode=payload.mode,
            use_mmr=payload.use_mmr,
        )
        draft = active_generator.generate(payload.query, contexts)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return active_verifier.verify(
            query=payload.query,
            draft=draft,
            contexts=contexts,
            retrieval_mode=payload.mode,
            used_mmr=payload.use_mmr,
            latency_ms=elapsed_ms,
        )

    return app
