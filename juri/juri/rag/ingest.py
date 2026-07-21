"""
Stage 1 of the RAG pipeline: INGESTION.

Read every policy document from disk, split it into overlapping chunks, and
attach metadata (source filename, section heading, chunk index) to each chunk.

That metadata is what makes *traceability* possible later: every answer can
point back to the exact document and section a fact came from.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from ..config import CHUNK_SIZE, CHUNK_OVERLAP, POLICIES_DIR


@dataclass
class Chunk:
    """A single retrievable unit of text plus everything needed to cite it."""
    text: str
    source: str          # filename, e.g. "vacation_policy.md"
    section: str         # nearest heading, e.g. "Annual Leave"
    chunk_id: int        # position within the document
    embedding: list = field(default=None, repr=False)

    @property
    def citation(self) -> str:
        """Human-readable citation label shown next to answers."""
        if self.section:
            return f"{self.source} · {self.section}"
        return self.source


def _read_documents(policies_dir: Path) -> List[tuple[str, str]]:
    """Return a list of (filename, full_text) for every policy file."""
    docs = []
    for path in sorted(policies_dir.glob("*")):
        if path.suffix.lower() in {".md", ".txt"} and path.is_file():
            docs.append((path.name, path.read_text(encoding="utf-8")))
    return docs


def _nearest_heading(text: str, position: int) -> str:
    """
    Find the most recent Markdown heading (# ...) before `position`.
    This lets each chunk remember which section it belongs to, so citations
    can say 'vacation_policy.md, Annual Leave' rather than just the filename.
    """
    heading = ""
    for match in re.finditer(r"^#{1,6}\s+(.*)$", text[:position], flags=re.MULTILINE):
        heading = match.group(1).strip()
    return heading


def _split_text(text: str, size: int, overlap: int) -> List[tuple[int, str]]:
    """
    Split text into overlapping windows. Returns (start_offset, chunk_text)
    so the caller can work out the section heading for each chunk.

    Overlap matters: without it, a sentence spanning a boundary could be lost
    from both chunks. With it, important context is preserved on both sides.
    """
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        # Try not to cut mid-sentence: back up to the last sentence end.
        if end < n:
            window = text[start:end]
            last_break = max(window.rfind(". "), window.rfind("\n"))
            if last_break > size * 0.5:  # only if it doesn't shrink the chunk too much
                end = start + last_break + 1
        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append((start, chunk_text))
        if end >= n:
            break
        start = end - overlap  # step back by `overlap` to create the overlap
    return chunks


def load_and_chunk(policies_dir: Path = POLICIES_DIR) -> List[Chunk]:
    """
    Full ingestion: read all documents and return a flat list of Chunks
    with source/section/id metadata ready for embedding.
    """
    all_chunks: List[Chunk] = []
    for filename, text in _read_documents(policies_dir):
        for idx, (offset, chunk_text) in enumerate(
            _split_text(text, CHUNK_SIZE, CHUNK_OVERLAP)
        ):
            all_chunks.append(
                Chunk(
                    text=chunk_text,
                    source=filename,
                    section=_nearest_heading(text, offset),
                    chunk_id=idx,
                )
            )
    return all_chunks
