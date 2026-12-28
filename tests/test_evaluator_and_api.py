"""Tests for the automated evaluation harness and FastAPI endpoints."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from hybrid_rag_eval.api import create_app
from hybrid_rag_eval.embeddings import LocalHashEmbeddingProvider
from hybrid_rag_eval.evaluator import EvalRunner, format_report_markdown, load_eval_cases
from hybrid_rag_eval.generator import GeminiGenerator
from hybrid_rag_eval.models import Chunk, RetrievedChunk
from hybrid_rag_eval.retrieval import HybridRetriever
from hybrid_rag_eval.store import SQLiteVectorStore


def test_eval_runner_on_sample_corpus() -> None:
    store = SQLiteVectorStore(":memory:", LocalHashEmbeddingProvider(dim=384))
    try:
        store.ingest_directory(Path("sample_corpus"))
        runner = EvalRunner(HybridRetriever(store))
        cases = load_eval_cases(Path("evals/golden_qa.jsonl"))
        report = runner.run(cases, top_k=5)
    finally:
        store.close()

    assert report.corpus_docs == 10
    assert len(report.strategies) == 4
    by_name = {s.strategy: s for s in report.strategies}
    assert by_name["hybrid_rrf"].recall_at_5 >= 0.85
    assert by_name["hybrid_rrf"].abstention_accuracy >= 0.75
    markdown = format_report_markdown(report)
    assert "| `hybrid_rrf` |" in markdown


def test_fastapi_endpoints_end_to_end() -> None:
    store = SQLiteVectorStore(":memory:", LocalHashEmbeddingProvider(dim=256))
    app = create_app(store=store)
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    ingest = client.post(
        "/ingest",
        json={
            "doc_id": "deploy",
            "content": "# Deployments\n\nCanary rollouts shift 5% traffic first and abort above 1% errors.",
        },
    )
    assert ingest.status_code == 200
    assert ingest.json()["updated"] is True

    query = client.post(
        "/query",
        json={"query": "What percentage traffic starts a canary rollout?", "mode": "hybrid"},
    )
    assert query.status_code == 200
    body = query.json()
    assert body["abstained"] is False
    assert body["citations"][0]["doc_id"] == "deploy"

    abstain = client.post(
        "/query",
        json={"query": "What is the cafeteria pizza schedule?", "mode": "hybrid"},
    )
    assert abstain.status_code == 200
    assert abstain.json()["abstained"] is True

    store.close()


def test_gemini_generator_uses_interactions_api_schema() -> None:
    fake_genai = MagicMock()
    fake_client = MagicMock()
    fake_client.interactions.create.return_value = SimpleNamespace(
        output_text='{"answer": "TTL is 15 minutes [auth::c000].", "cited_chunk_ids": ["auth::c000"]}'
    )
    fake_genai.Client.return_value = fake_client

    ctx = RetrievedChunk(
        chunk=Chunk(
            chunk_id="auth::c000",
            doc_id="auth",
            title="Auth",
            source_path="auth.md",
            section_path="Auth",
            text="TTL is 15 minutes.",
            start_line=1,
            end_line=2,
            chunk_index=0,
        ),
        score=0.9,
    )
    gen = GeminiGenerator(api_key="placeholder", model="gemini-helium")
    with patch.dict(
        "sys.modules", {"google": MagicMock(genai=fake_genai), "google.genai": fake_genai}
    ):
        draft = gen.generate("What is the TTL?", [ctx])

    assert draft.cited_chunk_ids == ["auth::c000"]
    call_kwargs = fake_client.interactions.create.call_args.kwargs
    assert call_kwargs["model"] == "gemini-helium"
    assert call_kwargs["store"] is False
    assert call_kwargs["response_format"]["mime_type"] == "application/json"
