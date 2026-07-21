"""
Stage 3 of the RAG pipeline: THE VECTOR STORE.

Holds every chunk together with its embedding, and answers the core question:
"given a query vector, which stored chunks are most similar in meaning?"

Similarity here is cosine similarity. Because all vectors are L2-normalised,
cosine similarity reduces to a plain dot product, which is fast and simple.

For a portfolio/thesis-scale corpus a flat in-memory store is the right call:
it is exact, dependency-free, and easy to explain. In production you would
swap this class for FAISS, Chroma, or pgvector behind the same interface.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import List, Tuple

from .ingest import Chunk


def _dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class VectorStore:
    def __init__(self) -> None:
        self.chunks: List[Chunk] = []

    # -- build & persist ----------------------------------------------------
    def add(self, chunks: List[Chunk]) -> None:
        self.chunks.extend(chunks)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.chunks, f)

    @classmethod
    def load(cls, path: Path) -> "VectorStore":
        store = cls()
        with open(path, "rb") as f:
            store.chunks = pickle.load(f)
        return store

    # -- search -------------------------------------------------------------
    def search(
        self, query_vec: List[float], top_k: int, min_score: float
    ) -> List[Tuple[Chunk, float]]:
        """Return the top_k most similar chunks as (chunk, score), best first."""
        scored: List[Tuple[Chunk, float]] = []
        for chunk in self.chunks:
            if chunk.embedding is None:
                continue
            score = _dot(query_vec, chunk.embedding)
            if score >= min_score:
                scored.append((chunk, score))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]

    def __len__(self) -> int:
        return len(self.chunks)
