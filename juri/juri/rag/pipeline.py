"""
The RAG pipeline, assembled.

This is the single object the rest of the app talks to. It wires the five
stages together:

    1. ingest   – load & chunk policy documents          (ingest.py)
    2. embed    – turn chunks and queries into vectors    (embeddings.py)
    3. store    – hold vectors, search by similarity      (vector_store.py)
    4. retrieve – top-k semantic search for a question     (this file)
    5. generate – grounded, cited answer from Claude       (generate.py)

Read top-to-bottom, `answer()` is the whole story of a RAG query.
"""
from __future__ import annotations

from typing import List, Tuple

from ..config import INDEX_PATH, TOP_K, MIN_SCORE, POLICIES_DIR
from .ingest import Chunk, load_and_chunk
from .embeddings import Embedder
from .vector_store import VectorStore
from .generate import Answer, generate_answer


class JuriRAG:
    def __init__(self) -> None:
        self.embedder = Embedder()
        self.store = VectorStore()

    # -- build (stages 1–3) -------------------------------------------------
    def build_index(self, policies_dir=POLICIES_DIR, persist: bool = True) -> int:
        """Ingest → embed → store. Returns the number of chunks indexed."""
        chunks: List[Chunk] = load_and_chunk(policies_dir)
        texts = [c.text for c in chunks]
        # TF-IDF backend must see the whole corpus before it can embed; other
        # backends implement fit() as a no-op.
        self.embedder.fit(texts)
        embeddings = self.embedder.embed(texts)
        for chunk, emb in zip(chunks, embeddings):
            chunk.embedding = emb
        self.store = VectorStore()
        self.store.add(chunks)
        if persist:
            self.store.save(INDEX_PATH)
        return len(self.store)

    def load_index(self) -> bool:
        if INDEX_PATH.exists():
            self.store = VectorStore.load(INDEX_PATH)
            # A query-time embedder that has corpus-level state (TF-IDF) must be
            # re-fitted on the stored chunk texts so that a freshly embedded
            # question lives in the same vector space as the stored chunks.
            if self.store.chunks:
                self.embedder.fit([c.text for c in self.store.chunks])
            return True
        return False

    def ensure_index(self) -> int:
        """Load a persisted index if present, else build one."""
        if not self.load_index() or len(self.store) == 0:
            return self.build_index()
        return len(self.store)

    # -- query (stages 4–5) -------------------------------------------------
    def retrieve(self, question: str) -> List[Tuple[Chunk, float]]:
        """Stage 4: embed the question and find the most similar chunks."""
        query_vec = self.embedder.embed_one(question)
        return self.store.search(query_vec, top_k=TOP_K, min_score=MIN_SCORE)

    def answer(self, question: str, mode: str = "conversational") -> Answer:
        """Full RAG query: retrieve relevant passages, then generate a cited answer.

        mode="conversational" -> employee-facing reply
        mode="structured"     -> regulation-style structured output (compliance shape)
        """
        retrieved = self.retrieve(question)
        return generate_answer(question, retrieved, mode=mode)

    # -- introspection (nice for the demo) ----------------------------------
    @property
    def info(self) -> dict:
        return {
            "chunks_indexed": len(self.store),
            "embedding_backend": self.embedder.backend,
        }
