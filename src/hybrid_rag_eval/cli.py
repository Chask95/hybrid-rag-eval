"""Click command-line interface for ingestion, querying, evaluation, and API serving."""

from __future__ import annotations

import json
import time

import click
import uvicorn

from hybrid_rag_eval.api import create_app
from hybrid_rag_eval.chunking import MarkdownChunker
from hybrid_rag_eval.config import Settings
from hybrid_rag_eval.embeddings import build_embedding_provider
from hybrid_rag_eval.evaluator import EvalRunner, format_report_markdown, load_eval_cases
from hybrid_rag_eval.generator import build_answer_generator
from hybrid_rag_eval.retrieval import HybridRetriever
from hybrid_rag_eval.store import SQLiteVectorStore
from hybrid_rag_eval.verifier import CitationVerifier


@click.group()
def main() -> None:
    """Hybrid BM25 + dense vector RAG engine and evaluation CLI."""


@main.command()
@click.argument("corpus_dir", type=click.Path(exists=True, file_okay=False))
@click.option("--db", default=None, help="Path to SQLite index database.")
@click.option("--max-chars", default=700, type=int, show_default=True)
@click.option("--overlap-chars", default=100, type=int, show_default=True)
def ingest(corpus_dir: str, db: str | None, max_chars: int, overlap_chars: int) -> None:
    """Ingest Markdown documents from CORPUS_DIR into the SQLite index."""
    settings = Settings(rag_db_path=db) if db else Settings()
    store = SQLiteVectorStore(settings.rag_db_path, build_embedding_provider(settings))
    try:
        summary = store.ingest_directory(
            corpus_dir, chunker=MarkdownChunker(max_chars=max_chars, overlap_chars=overlap_chars)
        )
        click.echo(json.dumps(summary, indent=2))
    finally:
        store.close()


@main.command()
@click.argument("question")
@click.option("--db", default=None, help="Path to SQLite index database.")
@click.option("--top-k", default=5, type=int, show_default=True)
@click.option(
    "--mode",
    type=click.Choice(["bm25", "dense", "hybrid"]),
    default="hybrid",
    show_default=True,
)
@click.option("--mmr", is_flag=True, help="Enable Maximal Marginal Relevance reranking.")
@click.option("--json-output", "as_json", is_flag=True, help="Print raw JSON response.")
def query(
    question: str,
    db: str | None,
    top_k: int,
    mode: str,
    mmr: bool,
    as_json: bool,
) -> None:
    """Query the index and print a citation-verified answer."""
    settings = Settings(rag_db_path=db) if db else Settings()
    store = SQLiteVectorStore(settings.rag_db_path, build_embedding_provider(settings))
    try:
        retriever = HybridRetriever(
            store=store,
            rrf_k=settings.rrf_k,
            dense_weight=settings.dense_weight,
            mmr_lambda=settings.mmr_lambda,
        )
        generator = build_answer_generator(settings)
        verifier = CitationVerifier(
            min_retrieval_score=settings.min_retrieval_score,
            min_grounding_ratio=settings.min_grounding_ratio,
        )

        t0 = time.perf_counter()
        contexts = retriever.retrieve(question, top_k=top_k, mode=mode, use_mmr=mmr)  # type: ignore[arg-type]
        draft = generator.generate(question, contexts)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        result = verifier.verify(
            query=question,
            draft=draft,
            contexts=contexts,
            retrieval_mode=mode,  # type: ignore[arg-type]
            used_mmr=mmr,
            latency_ms=elapsed_ms,
        )
    finally:
        store.close()

    if as_json:
        click.echo(result.model_dump_json(indent=2))
        return

    status = "ABSTAINED" if result.abstained else "GROUNDED"
    click.echo(
        f"[{status}] mode={result.retrieval_mode} mmr={result.used_mmr} grounding={result.grounding_ratio:.2f} latency={result.latency_ms:.1f}ms"
    )
    click.echo(result.answer)
    if result.abstention_reason:
        click.echo(f"Reason: {result.abstention_reason}")
    if result.citations:
        click.echo("\nCitations:")
        for cite in result.citations:
            click.echo(
                f"  - [{cite.chunk_id}] {cite.source_path}:{cite.start_line}-{cite.end_line} ({cite.section_path})"
            )


@main.command("eval")
@click.argument("eval_file", type=click.Path(exists=True, dir_okay=False))
@click.option("--corpus", type=click.Path(exists=True, file_okay=False), default=None)
@click.option("--db", default=":memory:", show_default=True)
@click.option("--top-k", default=5, type=int, show_default=True)
@click.option("--markdown", is_flag=True, help="Output a Markdown comparison table.")
def eval_cmd(eval_file: str, corpus: str | None, db: str, top_k: int, markdown: bool) -> None:
    """Run the golden QA benchmark across BM25, dense, hybrid RRF, and hybrid+MMR."""
    settings = Settings(rag_db_path=db)
    store = SQLiteVectorStore(db, build_embedding_provider(settings))
    try:
        if corpus:
            store.ingest_directory(corpus)
        retriever = HybridRetriever(
            store=store,
            rrf_k=settings.rrf_k,
            dense_weight=settings.dense_weight,
            mmr_lambda=settings.mmr_lambda,
        )
        runner = EvalRunner(
            retriever=retriever,
            generator=build_answer_generator(settings),
            verifier=CitationVerifier(
                min_retrieval_score=settings.min_retrieval_score,
                min_grounding_ratio=settings.min_grounding_ratio,
            ),
        )
        report = runner.run(load_eval_cases(eval_file), top_k=top_k)
    finally:
        store.close()

    if markdown:
        click.echo(format_report_markdown(report))
    else:
        click.echo(report.model_dump_json(indent=2))


@main.command()
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=8000, type=int, show_default=True)
@click.option("--db", default=None, help="Path to SQLite index database.")
def serve(host: str, port: int, db: str | None) -> None:
    """Start the FastAPI server."""
    settings = Settings(rag_db_path=db) if db else Settings()
    uvicorn.run(create_app(settings), host=host, port=port)
