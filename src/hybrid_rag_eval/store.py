"""Persistent SQLite vector store with mixed-embedding-space guard and in-memory BM25Okapi index."""

from __future__ import annotations

import math
import sqlite3
from collections import Counter
from pathlib import Path

import numpy as np

from hybrid_rag_eval.chunking import MarkdownChunker
from hybrid_rag_eval.embeddings import EmbeddingProvider, tokenize
from hybrid_rag_eval.models import Chunk, Document


class BM25Index:
    """Pure-Python BM25Okapi lexical index over document chunks."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._chunk_ids: list[str] = []
        self._doc_freqs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._idf: dict[str, float] = {}
        self._avgdl: float = 0.0

    def build(self, chunks: list[Chunk]) -> None:
        """Rebuild inverted frequency statistics from a list of chunks."""
        self._chunk_ids = [c.chunk_id for c in chunks]
        self._doc_freqs = []
        self._doc_lens = []
        df: Counter[str] = Counter()

        for chunk in chunks:
            tokens = tokenize(
                f"{chunk.title} {chunk.section_path} {chunk.text}", drop_stopwords=True
            )
            counts = Counter(tokens)
            self._doc_freqs.append(counts)
            self._doc_lens.append(len(tokens))
            for term in counts:
                df[term] += 1

        n_docs = len(chunks)
        self._avgdl = (sum(self._doc_lens) / n_docs) if n_docs else 0.0
        self._idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()
        }

    def score_all(self, query: str) -> np.ndarray:
        """Return BM25 scores aligned with internal chunk ordering."""
        n_docs = len(self._chunk_ids)
        scores = np.zeros(n_docs, dtype=np.float32)
        if n_docs == 0 or self._avgdl == 0.0:
            return scores

        q_tokens = tokenize(query, drop_stopwords=True)
        if not q_tokens:
            return scores

        for i in range(n_docs):
            tf_map = self._doc_freqs[i]
            dl = self._doc_lens[i]
            norm = self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
            total = 0.0
            for term in q_tokens:
                tf = tf_map.get(term)
                if tf is None:
                    continue
                idf = self._idf.get(term, 0.0)
                total += idf * ((tf * (self.k1 + 1.0)) / (tf + norm))
            scores[i] = total
        return scores


class SQLiteVectorStore:
    """SQLite-backed document, chunk, and float32 embedding store with idempotent ingestion."""

    def __init__(self, db_path: str | Path, embedder: EmbeddingProvider) -> None:
        self.db_path = Path(db_path)
        self.embedder = embedder
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._init_schema()
        self._check_or_set_metadata()

        self._chunks: list[Chunk] = []
        self._embeddings: np.ndarray = np.zeros((0, self.embedder.dim), dtype=np.float32)
        self._bm25 = BM25Index()
        self._reload_cache()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS index_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                source_path TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                chunk_count INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                title TEXT NOT NULL,
                source_path TEXT NOT NULL,
                section_path TEXT NOT NULL,
                text TEXT NOT NULL,
                start_line INTEGER NOT NULL,
                end_line INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                embedding BLOB NOT NULL,
                FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
            );
            """
        )
        self._conn.commit()

    def _check_or_set_metadata(self) -> None:
        rows = {
            row["key"]: row["value"]
            for row in self._conn.execute("SELECT key, value FROM index_metadata").fetchall()
        }
        expected_provider = self.embedder.provider_name
        expected_dim = str(self.embedder.dim)

        if not rows:
            with self._conn:
                self._conn.execute(
                    "INSERT INTO index_metadata (key, value) VALUES (?, ?)",
                    ("embedding_provider", expected_provider),
                )
                self._conn.execute(
                    "INSERT INTO index_metadata (key, value) VALUES (?, ?)",
                    ("embedding_dim", expected_dim),
                )
            return

        stored_provider = rows.get("embedding_provider")
        stored_dim = rows.get("embedding_dim")
        if stored_provider != expected_provider or stored_dim != expected_dim:
            raise ValueError(
                "Embedding space mismatch: index was built with "
                f"provider={stored_provider!r} dim={stored_dim!r}, "
                f"but current configuration is provider={expected_provider!r} dim={expected_dim!r}. "
                "Use a new database path or rebuild the index."
            )

    def _reload_cache(self) -> None:
        rows = self._conn.execute(
            """
            SELECT chunk_id, doc_id, title, source_path, section_path,
                   text, start_line, end_line, chunk_index, embedding
            FROM chunks
            ORDER BY doc_id, chunk_index
            """
        ).fetchall()

        chunks: list[Chunk] = []
        vectors: list[np.ndarray] = []
        for row in rows:
            chunks.append(
                Chunk(
                    chunk_id=row["chunk_id"],
                    doc_id=row["doc_id"],
                    title=row["title"],
                    source_path=row["source_path"],
                    section_path=row["section_path"],
                    text=row["text"],
                    start_line=row["start_line"],
                    end_line=row["end_line"],
                    chunk_index=row["chunk_index"],
                )
            )
            vec = np.frombuffer(row["embedding"], dtype=np.float32)
            vectors.append(vec)

        self._chunks = chunks
        if vectors:
            self._embeddings = np.vstack(vectors).astype(np.float32, copy=False)
        else:
            self._embeddings = np.zeros((0, self.embedder.dim), dtype=np.float32)
        self._bm25.build(self._chunks)

    @property
    def chunks(self) -> list[Chunk]:
        return self._chunks

    @property
    def embeddings(self) -> np.ndarray:
        return self._embeddings

    @property
    def bm25_index(self) -> BM25Index:
        return self._bm25

    def upsert_document(self, doc: Document, chunker: MarkdownChunker) -> tuple[bool, int]:
        """Idempotently ingest or update a document.

        Returns `(updated, chunk_count)` where `updated` is False if the SHA-256 hash matched.
        """
        existing = self._conn.execute(
            "SELECT content_hash, chunk_count FROM documents WHERE doc_id = ?",
            (doc.doc_id,),
        ).fetchone()
        if existing and existing["content_hash"] == doc.content_hash:
            return False, int(existing["chunk_count"])

        chunks = chunker.chunk_document(doc)
        embed_inputs = [f"title: {c.title} | section: {c.section_path} | {c.text}" for c in chunks]
        vectors = self.embedder.embed_documents(embed_inputs)

        with self._conn:
            self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc.doc_id,))
            self._conn.execute(
                """
                INSERT INTO documents (doc_id, title, source_path, content_hash, chunk_count)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    title = excluded.title,
                    source_path = excluded.source_path,
                    content_hash = excluded.content_hash,
                    chunk_count = excluded.chunk_count
                """,
                (doc.doc_id, doc.title, doc.source_path, doc.content_hash, len(chunks)),
            )
            self._conn.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, doc_id, title, source_path, section_path,
                    text, start_line, end_line, chunk_index, embedding
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c.chunk_id,
                        c.doc_id,
                        c.title,
                        c.source_path,
                        c.section_path,
                        c.text,
                        c.start_line,
                        c.end_line,
                        c.chunk_index,
                        vectors[i].astype(np.float32).tobytes(),
                    )
                    for i, c in enumerate(chunks)
                ],
            )
        self._reload_cache()
        return True, len(chunks)

    def ingest_directory(
        self, corpus_dir: str | Path, chunker: MarkdownChunker | None = None
    ) -> dict[str, int]:
        """Recursively ingest all `.md` files in `corpus_dir`."""
        root = Path(corpus_dir)
        if not root.exists():
            raise FileNotFoundError(f"Corpus directory not found: {root}")
        root_real = root.resolve()
        active_chunker = chunker or MarkdownChunker()
        md_files = sorted(p for p in root.rglob("*.md") if p.resolve().is_relative_to(root_real))

        docs_updated = 0
        docs_skipped = 0
        total_chunks = 0
        for path in md_files:
            rel_id = str(path.relative_to(root).with_suffix("").as_posix()).replace("/", "__")
            doc = active_chunker.build_document(path, doc_id=rel_id)
            updated, count = self.upsert_document(doc, active_chunker)
            if updated:
                docs_updated += 1
            else:
                docs_skipped += 1
            total_chunks += count

        return {
            "documents_seen": len(md_files),
            "documents_updated": docs_updated,
            "documents_skipped": docs_skipped,
            "chunks_indexed": total_chunks,
        }

    def stats(self) -> dict[str, object]:
        """Return index counts and persisted embedding metadata."""
        doc_count = self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        chunk_count = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return {
            "documents": int(doc_count),
            "chunks": int(chunk_count),
            "embedding_provider": self.embedder.provider_name,
            "embedding_dim": self.embedder.dim,
            "db_path": str(self.db_path),
        }
