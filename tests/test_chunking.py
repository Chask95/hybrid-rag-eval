"""Tests for heading-aware Markdown chunking."""

from pathlib import Path

import pytest

from hybrid_rag_eval.chunking import MarkdownChunker, compute_content_hash


def test_chunker_preserves_section_paths_and_line_spans() -> None:
    content = (
        "# Service Guide\n\n"
        "Intro paragraph explaining the service.\n\n"
        "## Authentication\n\n"
        "Use short-lived JWT tokens.\n\n"
        "### Rotation\n\n"
        "Rotate refresh tokens on every request.\n"
    )
    chunker = MarkdownChunker(max_chars=120, overlap_chars=20)
    from hybrid_rag_eval.models import Document

    doc = Document(
        doc_id="guide",
        title="Service Guide",
        source_path="guide.md",
        content=content,
        content_hash=compute_content_hash(content),
    )
    chunks = chunker.chunk_document(doc)

    assert len(chunks) >= 2
    assert chunks[0].chunk_id == "guide::c000"
    assert chunks[0].start_line == 1
    assert any("Authentication" in c.section_path for c in chunks)
    assert any("Rotation" in c.section_path for c in chunks)
    for chunk in chunks:
        assert chunk.end_line >= chunk.start_line


def test_chunker_never_splits_fenced_code_block() -> None:
    code_lines = "\n".join(f"line_{i} = 'value_{i}'" for i in range(20))
    content = f"# Code Doc\n\n```python\n{code_lines}\n```\n\nAfter block.\n"
    chunker = MarkdownChunker(max_chars=180, overlap_chars=20)
    from hybrid_rag_eval.models import Document

    doc = Document(
        doc_id="code",
        title="Code Doc",
        source_path="code.md",
        content=content,
        content_hash=compute_content_hash(content),
    )
    chunks = chunker.chunk_document(doc)
    code_chunks = [c for c in chunks if "```python" in c.text]
    assert len(code_chunks) == 1
    assert "line_19 = 'value_19'" in code_chunks[0].text
    assert code_chunks[0].text.count("```") == 2


def test_chunker_validates_parameters() -> None:
    with pytest.raises(ValueError, match="max_chars"):
        MarkdownChunker(max_chars=50)
    with pytest.raises(ValueError, match="overlap_chars"):
        MarkdownChunker(max_chars=200, overlap_chars=200)


def test_build_document_from_disk(tmp_path: Path) -> None:
    md_file = tmp_path / "sample.md"
    md_file.write_text("# My Title\n\nBody text.\n", encoding="utf-8")
    doc = MarkdownChunker().build_document(md_file)
    assert doc.doc_id == "sample"
    assert doc.title == "My Title"
    assert len(doc.content_hash) == 64
