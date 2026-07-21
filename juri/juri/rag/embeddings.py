"""
Stage 2 of the RAG pipeline: EMBEDDINGS.

An embedding turns a piece of text into a list of numbers (a vector) that
captures its *meaning*. Texts with similar meaning end up as nearby vectors,
even if they use different words. This is what lets us search by meaning
(semantic search) instead of by keyword.

Three backends, tried in order of quality:

  1. sentence-transformers  - a real neural embedding model (best; needs the
                              model weights, downloaded once on a normal machine).
  2. tf-idf                 - a classic vector-space model fitted on the corpus
                              (good, fully offline, no downloads).
  3. hashing                - a deterministic bag-of-words hash (last resort,
                              always works).

The pipeline therefore runs anywhere, and upgrades itself automatically to the
best backend available in the environment.
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import List

from ..config import EMBEDDING_MODEL, EMBEDDING_DIM


class Embedder:
    def __init__(self) -> None:
        self._st_model = None       # sentence-transformers
        self._tfidf = None          # fitted TfidfVectorizer
        self._backend = "hashing"

        # Try the neural model first.
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            self._st_model = SentenceTransformer(EMBEDDING_MODEL)
            self._backend = "sentence-transformers"
            return
        except Exception:
            self._st_model = None

        # Fall back to TF-IDF if scikit-learn is present.
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore

            self._TfidfVectorizer = TfidfVectorizer
            self._backend = "tf-idf"
        except Exception:
            self._backend = "hashing"

    @property
    def backend(self) -> str:
        return self._backend

    # -- fitting (only TF-IDF needs to see the whole corpus first) ----------
    def fit(self, corpus: List[str]) -> None:
        """Fit corpus-level state. Only TF-IDF uses this; others ignore it."""
        if self._backend == "tf-idf":
            self._tfidf = self._TfidfVectorizer(
                lowercase=True, stop_words="english", ngram_range=(1, 2)
            )
            self._tfidf.fit(corpus)

    # -- public API ---------------------------------------------------------
    def embed(self, texts: List[str]) -> List[List[float]]:
        if self._backend == "sentence-transformers":
            vecs = self._st_model.encode(texts, normalize_embeddings=True)
            return [v.tolist() for v in vecs]
        if self._backend == "tf-idf" and self._tfidf is not None:
            mat = self._tfidf.transform(texts)  # already L2-normalised by sklearn
            return mat.toarray().tolist()
        return [self._hash_embed(t) for t in texts]

    def embed_one(self, text: str) -> List[float]:
        return self.embed([text])[0]

    # -- last-resort backend ------------------------------------------------
    @staticmethod
    def _hash_embed(text: str) -> List[float]:
        """Deterministic bag-of-words hashing embedding, L2-normalised."""
        vec = [0.0] * EMBEDDING_DIM
        for tok in re.findall(r"[a-zA-Z]+", text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            vec[h % EMBEDDING_DIM] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]
