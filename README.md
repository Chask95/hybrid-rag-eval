# hybrid-rag-eval

Hybrid BM25 + dense vector RAG engine with weighted Reciprocal Rank Fusion (RRF), Maximal Marginal Relevance (MMR) diversity reranking, post-generation citation grounding verification with explicit abstention, and an automated golden-set evaluation harness.

Runs end-to-end **offline with zero API keys** using deterministic feature-hashed embeddings and an extractive baseline generator, and plugs cleanly into **Gemini** (`gemini-embedding-001` + `gemini-helium` via the Interactions API) or any **OpenAI-compatible** endpoint (OpenAI, Ollama, vLLM).

## Architecture

```mermaid
flowchart LR
    Docs["Markdown Corpus"] --> Chunker["MarkdownChunker<br/>(heading-aware, code-safe)"]
    Chunker --> Store[("SQLiteVectorStore<br/>(WAL + SHA-256 + space guard)")]
    Query["User Query"] --> BM25["BM25Okapi<br/>(lexical rank)"]
    Query --> Dense["EmbeddingProvider<br/>(cosine dot product)"]
    Store --> BM25
    Store --> Dense
    BM25 --> RRF["Weighted RRF Fusion"]
    Dense --> RRF
    RRF --> MMR["Optional MMR<br/>(diversity rerank)"]
    MMR --> Gen["AnswerGenerator<br/>(extractive / Gemini / OpenAI-compat)"]
    Gen --> Ver["CitationVerifier<br/>(ID check + grounding + abstention)"]
    Ver --> Out["AnswerResponse<br/>(CLI / FastAPI / Eval)"]
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for schema details, fusion math, and scaling notes.

## Key Capabilities

- **Heading-aware chunking**: Preserves section hierarchy (`Title > Section > Subsection`), 1-indexed line ranges, and never splits fenced code blocks (` ``` `). Oversized non-code blocks split on sentence boundaries with overlap.
- **Persistent SQLite + NumPy store**: Idempotent ingestion via normalized SHA-256 content hashes. Stores `embedding_provider` and `embedding_dim` in `index_metadata` and raises `ValueError` on mixed-embedding-space access.
- **Hybrid retrieval**: Compares `bm25`, `dense`, `hybrid` (weighted RRF with zero-match masking), and `hybrid + mmr` (`3 * top_k` candidate pool).
- **Citation verification & abstention**: Strips hallucinated chunk IDs, measures lexical content-term grounding against cited chunks, and abstains cleanly when retrieval support, query-term coverage, or grounding ratio drops below threshold.
- **Automated eval harness**: Benchmarks all four strategies against a JSONL golden set on `Recall@3`, `Recall@5`, `MRR@5`, `nDCG@5`, grounding rate, abstention accuracy, and p50/p95 latency.

## Quickstart

### Local (Zero API Keys)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Ingest the bundled 10-doc engineering corpus
hybrid-rag-eval ingest sample_corpus --db data/rag_index.db

# Query with hybrid RRF + MMR reranking
hybrid-rag-eval query "How does the gateway handle Redis failures?" \
  --db data/rag_index.db --mode hybrid --mmr

# Run the golden QA evaluation harness across all 4 strategies
hybrid-rag-eval eval evals/golden_qa.jsonl --corpus sample_corpus --markdown
```

### With Gemini or OpenAI-Compatible Backends

Copy `.env.example` to `.env`, set `EMBEDDING_PROVIDER` / `GENERATION_PROVIDER` and your key, and install the optional extra for Gemini:

```bash
pip install -e ".[gemini]"
export EMBEDDING_PROVIDER=gemini
export GENERATION_PROVIDER=gemini
export GEMINI_API_KEY=your-api-key-here
```

For Ollama / vLLM / OpenAI, set `EMBEDDING_PROVIDER=openai-compat`, `GENERATION_PROVIDER=openai-compat`, and `OPENAI_BASE_URL`.

### Docker

```bash
docker compose up --build
# Service listens on http://localhost:8000 with /health, /stats, /ingest, and /query
```

Or run the evaluation benchmark directly inside the container:

```bash
docker build -t hybrid-rag-eval .
docker run --rm hybrid-rag-eval \
  hybrid-rag-eval eval evals/golden_qa.jsonl --corpus sample_corpus --markdown
```

## HTTP API

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Liveness check with index counts and embedding metadata |
| `GET` | `/stats` | Current document/chunk counts and persisted embedding config |
| `POST` | `/ingest` | Ingest a `directory` path or inline `{doc_id, content}` Markdown |
| `POST` | `/query` | Run retrieval, generation, and citation verification (`mode`, `top_k`, `use_mmr`) |

## Measured Benchmark Output

Executed against the bundled `sample_corpus/` (10 Markdown engineering docs, 44 chunks) and `evals/golden_qa.jsonl` (20 answerable + 4 out-of-scope unanswerable cases) using offline `local-hash` embeddings (`384d`) and `ExtractiveGroundedGenerator`:

```text
Corpus: 10 docs / 44 chunks | Embeddings: `local-hash` (384d) | top_k=5

| Strategy | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | Grounding | Abstention Acc. | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.55 | 0.91 |
| `dense` | 1.000 | 1.000 | 1.000 | 1.000 | 0.900 | 1.000 | 0.54 | 0.62 |
| `hybrid_rrf` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.52 | 0.65 |
| `hybrid_rrf_mmr` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.63 | 0.77 |
```

Sample grounded query output:

```text
[GROUNDED] mode=hybrid mmr=True grounding=1.00 latency=1.8ms
If Redis becomes unreachable or exceeds a 50 ms command timeout, the API gateway fails open for authenticated `pro` and `enterprise` traffic while applying a conservative local in-memory cap of 30 requests/min to anonymous routes [rate_limiting::c003]. Gateway alerts fire if Redis error rates stay above 1% for 2 minutes [rate_limiting::c003]. **L2 (Redis Cluster)**: Shared across pods with key prefixes formatted as `{service}:{env}:{schema_version}:{entity}:{id}` [caching_strategy::c001].

Citations:
  - [rate_limiting::c003] sample_corpus/rate_limiting.md:26-28 (API Rate Limiting and Quota Enforcement > Fail-Open Strategy)
  - [caching_strategy::c001] sample_corpus/caching_strategy.md:3-9 (Caching Strategy and Invalidation > Cache Tiers)
```

Sample out-of-scope abstention:

```text
[ABSTAINED] mode=hybrid mmr=False grounding=0.00 latency=0.7ms
Insufficient grounded evidence in the indexed corpus to answer this question reliably.
Reason: low_retrieval_support(bm25=0.00,dense=0.17,coverage=0.00)
```

## Development

```bash
ruff check .
ruff format --check .
pytest -v
```

## Limitations & Tradeoffs

- **Offline benchmark saturation**: The bundled 10-document corpus covers distinct engineering topics, so `Recall@5` saturates at `1.000` across strategies. The harness becomes most discriminative on larger, overlapping corpora (100+ docs) with semantic paraphrases where `local-hash` embeddings underperform neural embeddings (`gemini-embedding-001` or dense local models).
- **Lexical grounding vs. entailment**: `CitationVerifier` checks chunk ID membership and content-term overlap rather than running an NLI cross-encoder or LLM-as-judge. This keeps verification deterministic, fast (<1 ms), and zero-cost, but it will not catch subtle negation flips (e.g., claiming "enabled" when the chunk says "disabled").
- **Single-node storage**: `SQLiteVectorStore` keeps vectors in SQLite blobs and performs exact matrix multiplication in NumPy. This is simple and reliable up to tens of thousands of chunks; beyond ~100k chunks, move to an ANN index (`pgvector`, Qdrant, or FAISS).
- **BM25 rebuild on write**: `BM25Index` rebuilds in memory after document upserts, favoring implementation clarity over incremental inverted-index maintenance.

## License

MIT — see [LICENSE](LICENSE).
