"""Heading-aware Markdown chunking that preserves fenced code blocks and line spans."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from hybrid_rag_eval.models import Chunk, Document

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^(`{3,}|~{3,})")


def compute_content_hash(content: str) -> str:
    """Return a stable SHA-256 hex digest for normalized document content."""
    normalized = content.replace("\r\n", "\n").strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def extract_title(content: str, fallback: str) -> str:
    """Extract the first level-1 Markdown heading as document title."""
    for line in content.splitlines():
        match = _HEADING_RE.match(line.strip())
        if match and len(match.group(1)) == 1:
            return match.group(2).strip()
    return fallback


class _Block:
    __slots__ = ("text", "start_line", "end_line", "section_path", "is_heading")

    def __init__(
        self,
        text: str,
        start_line: int,
        end_line: int,
        section_path: str,
        is_heading: bool = False,
    ) -> None:
        self.text = text
        self.start_line = start_line
        self.end_line = end_line
        self.section_path = section_path
        self.is_heading = is_heading


class MarkdownChunker:
    """Split Markdown documents along heading and block boundaries without breaking code fences."""

    def __init__(self, max_chars: int = 700, overlap_chars: int = 100) -> None:
        if max_chars < 100:
            raise ValueError("max_chars must be at least 100")
        if overlap_chars < 0 or overlap_chars >= max_chars:
            raise ValueError("overlap_chars must satisfy 0 <= overlap_chars < max_chars")
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars

    def build_document(self, path: Path, doc_id: str | None = None) -> Document:
        """Read a Markdown file from disk into a Document model."""
        content = path.read_text(encoding="utf-8")
        resolved_id = doc_id or path.stem
        return Document(
            doc_id=resolved_id,
            title=extract_title(content, fallback=resolved_id),
            source_path=str(path.as_posix()),
            content=content,
            content_hash=compute_content_hash(content),
        )

    def chunk_document(self, doc: Document) -> list[Chunk]:
        """Chunk a Document into deterministic heading-annotated Chunks."""
        blocks = self._parse_blocks(doc.content)
        if not blocks:
            return []

        chunks: list[Chunk] = []
        current: list[_Block] = []
        current_len = 0
        current_section = blocks[0].section_path

        def flush() -> None:
            nonlocal current, current_len
            if not current:
                return
            combined = "\n\n".join(b.text for b in current).strip()
            if not combined:
                current = []
                current_len = 0
                return
            chunk_index = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}::c{chunk_index:03d}",
                    doc_id=doc.doc_id,
                    title=doc.title,
                    source_path=doc.source_path,
                    section_path=current[0].section_path,
                    text=combined,
                    start_line=current[0].start_line,
                    end_line=current[-1].end_line,
                    chunk_index=chunk_index,
                )
            )
            # Carry trailing blocks for context overlap within the same section.
            overlap_blocks: list[_Block] = []
            overlap_len = 0
            if self.overlap_chars > 0:
                for block in reversed(current):
                    if block.is_heading:
                        continue
                    block_len = len(block.text)
                    if block_len > self.overlap_chars or (
                        overlap_len + block_len > self.overlap_chars and overlap_blocks
                    ):
                        break
                    overlap_blocks.append(block)
                    overlap_len += block_len + 2
                overlap_blocks.reverse()
            current = overlap_blocks
            current_len = sum(len(b.text) for b in current) + max(0, len(current) - 1) * 2

        for block in blocks:
            block_len = len(block.text)
            if block.is_heading and current:
                # Start a fresh chunk on major section changes once existing content is substantial.
                if current_len >= self.max_chars // 3 or block.section_path != current_section:
                    flush()
                    # Do not carry overlap across heading boundaries.
                    current = []
                    current_len = 0
                current_section = block.section_path
            elif current and current_len + block_len + 2 > self.max_chars:
                flush()
                if block.section_path != current_section:
                    current = []
                    current_len = 0
                current_section = block.section_path

            # If a single non-code paragraph exceeds max_chars, keep it intact if code fence,
            # otherwise split on sentence/word boundaries.
            if block_len > self.max_chars and not _FENCE_RE.match(block.text.lstrip()):
                if current:
                    flush()
                    current = []
                    current_len = 0
                for sub_text in self._split_oversized_text(block.text):
                    chunk_index = len(chunks)
                    chunks.append(
                        Chunk(
                            chunk_id=f"{doc.doc_id}::c{chunk_index:03d}",
                            doc_id=doc.doc_id,
                            title=doc.title,
                            source_path=doc.source_path,
                            section_path=block.section_path,
                            text=sub_text,
                            start_line=block.start_line,
                            end_line=block.end_line,
                            chunk_index=chunk_index,
                        )
                    )
                continue

            current.append(block)
            current_len += block_len + (2 if len(current) > 1 else 0)
            current_section = block.section_path

        flush()
        return chunks

    def _parse_blocks(self, content: str) -> list[_Block]:
        lines = content.replace("\r\n", "\n").split("\n")
        blocks: list[_Block] = []
        heading_stack: list[tuple[int, str]] = []

        def section_path() -> str:
            return " > ".join(title for _, title in heading_stack) or "Root"

        i = 0
        n = len(lines)
        while i < n:
            line = lines[i]
            stripped = line.strip()

            if not stripped:
                i += 1
                continue

            heading_match = _HEADING_RE.match(stripped)
            if heading_match:
                level = len(heading_match.group(1))
                title = heading_match.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                blocks.append(
                    _Block(
                        text=stripped,
                        start_line=i + 1,
                        end_line=i + 1,
                        section_path=section_path(),
                        is_heading=True,
                    )
                )
                i += 1
                continue

            fence_match = _FENCE_RE.match(stripped)
            if fence_match:
                marker = fence_match.group(1)[0]
                marker_len = len(fence_match.group(1))
                start = i
                buf = [line]
                i += 1
                while i < n:
                    buf.append(lines[i])
                    close_stripped = lines[i].strip()
                    if close_stripped.startswith(marker * marker_len) and (
                        len(close_stripped.rstrip(marker)) == 0
                    ):
                        i += 1
                        break
                    i += 1
                blocks.append(
                    _Block(
                        text="\n".join(buf).rstrip(),
                        start_line=start + 1,
                        end_line=i,
                        section_path=section_path(),
                    )
                )
                continue

            # Regular paragraph or list block.
            start = i
            buf = [line]
            i += 1
            while i < n:
                nxt = lines[i]
                nxt_stripped = nxt.strip()
                if (
                    not nxt_stripped
                    or _HEADING_RE.match(nxt_stripped)
                    or _FENCE_RE.match(nxt_stripped)
                ):
                    break
                buf.append(nxt)
                i += 1
            blocks.append(
                _Block(
                    text="\n".join(buf).rstrip(),
                    start_line=start + 1,
                    end_line=i,
                    section_path=section_path(),
                )
            )

        return blocks

    def _split_oversized_text(self, text: str) -> list[str]:
        parts: list[str] = []
        remaining = text.strip()
        while len(remaining) > self.max_chars:
            cut = remaining.rfind(". ", 0, self.max_chars)
            if cut < self.max_chars // 3:
                cut = remaining.rfind(" ", 0, self.max_chars)
            if cut < 1:
                cut = self.max_chars
            else:
                cut += 1
            parts.append(remaining[:cut].strip())
            start = max(0, cut - self.overlap_chars)
            remaining = remaining[start:].strip()
        if remaining:
            parts.append(remaining)
        return parts
