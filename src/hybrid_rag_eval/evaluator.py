"""Automated golden-set evaluation runner comparing retrieval and reranking strategies."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from hybrid_rag_eval.generator import AnswerGenerator, ExtractiveGroundedGenerator
from hybrid_rag_eval.models import EvalCase, EvalReport, RetrievalMode, StrategyMetrics
from hybrid_rag_eval.retrieval import HybridRetriever
from hybrid_rag_eval.verifier import CitationVerifier

DEFAULT_STRATEGIES: list[tuple[str, RetrievalMode, bool]] = [
    ("bm25", "bm25", False),
    ("dense", "dense", False),
    ("hybrid_rrf", "hybrid", False),
    ("hybrid_rrf_mmr", "hybrid", True),
]


def load_eval_cases(path: str | Path) -> list[EvalCase]:
    """Load evaluation cases from a JSONL file."""
    cases: list[EvalCase] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        cases.append(EvalCase.model_validate(json.loads(stripped)))
    return cases


def _compute_recall_at_k(ranked_doc_ids: list[str], expected: set[str], k: int) -> float:
    if not expected:
        return 0.0
    hits = len(set(ranked_doc_ids[:k]) & expected)
    return hits / len(expected)


def _compute_mrr_at_k(ranked_doc_ids: list[str], expected: set[str], k: int) -> float:
    for idx, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        if doc_id in expected:
            return 1.0 / idx
    return 0.0


def _compute_ndcg_at_k(ranked_doc_ids: list[str], expected: set[str], k: int) -> float:
    if not expected:
        return 0.0
    seen: set[str] = set()
    dcg = 0.0
    for idx, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        if doc_id in expected and doc_id not in seen:
            seen.add(doc_id)
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(len(expected), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0.0 else 0.0


class EvalRunner:
    """Evaluates retrieval strategies on a golden QA JSONL dataset."""

    def __init__(
        self,
        retriever: HybridRetriever,
        generator: AnswerGenerator | None = None,
        verifier: CitationVerifier | None = None,
    ) -> None:
        self.retriever = retriever
        self.generator = generator or ExtractiveGroundedGenerator()
        self.verifier = verifier or CitationVerifier()

    def run(
        self,
        cases: list[EvalCase],
        top_k: int = 5,
        strategies: list[tuple[str, RetrievalMode, bool]] | None = None,
    ) -> EvalReport:
        """Run all configured strategies and aggregate metrics."""
        active_strategies = strategies or DEFAULT_STRATEGIES
        stats = self.retriever.store.stats()
        results: list[StrategyMetrics] = []

        for name, mode, use_mmr in active_strategies:
            recalls_3: list[float] = []
            recalls_5: list[float] = []
            mrrs_5: list[float] = []
            ndcgs_5: list[float] = []
            grounding_ratios: list[float] = []
            abstention_hits = 0
            num_unanswerable = 0
            latencies: list[float] = []

            for case in cases:
                t0 = time.perf_counter()
                retrieved = self.retriever.retrieve(
                    case.query, top_k=top_k, mode=mode, use_mmr=use_mmr
                )
                draft = self.generator.generate(case.query, retrieved)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                latencies.append(elapsed_ms)

                response = self.verifier.verify(
                    query=case.query,
                    draft=draft,
                    contexts=retrieved,
                    retrieval_mode=mode,
                    used_mmr=use_mmr,
                    latency_ms=elapsed_ms,
                )

                if case.unanswerable:
                    num_unanswerable += 1
                    if response.abstained:
                        abstention_hits += 1
                    continue

                expected = set(case.expected_doc_ids)
                ranked_docs = [item.chunk.doc_id for item in retrieved]
                recalls_3.append(_compute_recall_at_k(ranked_docs, expected, 3))
                recalls_5.append(_compute_recall_at_k(ranked_docs, expected, 5))
                mrrs_5.append(_compute_mrr_at_k(ranked_docs, expected, 5))
                ndcgs_5.append(_compute_ndcg_at_k(ranked_docs, expected, 5))
                grounding_ratios.append(response.grounding_ratio if not response.abstained else 0.0)

            num_answerable = len(cases) - num_unanswerable
            lat_arr = np.asarray(latencies, dtype=np.float32) if latencies else np.zeros(1)
            results.append(
                StrategyMetrics(
                    strategy=name,
                    mode=mode,
                    use_mmr=use_mmr,
                    num_cases=len(cases),
                    num_answerable=num_answerable,
                    num_unanswerable=num_unanswerable,
                    recall_at_3=round(float(np.mean(recalls_3)) if recalls_3 else 0.0, 4),
                    recall_at_5=round(float(np.mean(recalls_5)) if recalls_5 else 0.0, 4),
                    mrr_at_5=round(float(np.mean(mrrs_5)) if mrrs_5 else 0.0, 4),
                    ndcg_at_5=round(float(np.mean(ndcgs_5)) if ndcgs_5 else 0.0, 4),
                    grounding_rate=round(
                        float(np.mean(grounding_ratios)) if grounding_ratios else 0.0, 4
                    ),
                    abstention_accuracy=round(
                        (abstention_hits / num_unanswerable) if num_unanswerable else 1.0, 4
                    ),
                    p50_latency_ms=round(float(np.percentile(lat_arr, 50)), 2),
                    p95_latency_ms=round(float(np.percentile(lat_arr, 95)), 2),
                )
            )

        return EvalReport(
            corpus_docs=int(stats["documents"]),
            corpus_chunks=int(stats["chunks"]),
            embedding_provider=str(stats["embedding_provider"]),
            embedding_dim=int(stats["embedding_dim"]),
            top_k=top_k,
            strategies=results,
        )


def format_report_markdown(report: EvalReport) -> str:
    """Render an EvalReport as a GitHub-flavored Markdown comparison table."""
    lines = [
        f"Corpus: {report.corpus_docs} docs / {report.corpus_chunks} chunks | "
        f"Embeddings: `{report.embedding_provider}` ({report.embedding_dim}d) | top_k={report.top_k}",
        "",
        "| Strategy | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | Grounding | Abstention Acc. | p50 (ms) | p95 (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in report.strategies:
        lines.append(
            f"| `{s.strategy}` | {s.recall_at_3:.3f} | {s.recall_at_5:.3f} | {s.mrr_at_5:.3f} | "
            f"{s.ndcg_at_5:.3f} | {s.grounding_rate:.3f} | {s.abstention_accuracy:.3f} | "
            f"{s.p50_latency_ms:.2f} | {s.p95_latency_ms:.2f} |"
        )
    return "\n".join(lines)
