"""
Central configuration for Juri.

Everything tunable lives here so the rest of the code stays clean and so a
reviewer can see, in one place, exactly how the RAG pipeline is parameterised.
"""
from __future__ import annotations

import os
from pathlib import Path

# --- Paths -----------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
POLICIES_DIR = DATA_DIR / "policies"          # source HR policy documents (.md / .txt)
INDEX_PATH = DATA_DIR / "vector_index.pkl"    # persisted vector store

# --- Chunking --------------------------------------------------------------
# We split documents into overlapping chunks so that (a) each chunk is small
# enough to embed meaningfully, and (b) overlap prevents an answer from being
# cut in half at a chunk boundary.
CHUNK_SIZE = 900          # characters per chunk (roughly a paragraph or two)
CHUNK_OVERLAP = 150       # characters shared between neighbouring chunks

# --- Retrieval -------------------------------------------------------------
TOP_K = 4                 # how many chunks to retrieve per question
MIN_SCORE = 0.05          # discard retrieved chunks below this similarity

# --- Embeddings ------------------------------------------------------------
# We prefer a local sentence-transformers model so the demo runs with no API
# key and no network. If it is unavailable we fall back to a deterministic
# hashing embedding (lower quality but always works, keeps the demo alive).
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384       # dimensionality of all-MiniLM-L6-v2

# --- Generation (Anthropic Claude) -----------------------------------------
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
CLAUDE_MODEL = "claude-sonnet-4-5"     # generation model for grounded answers
CLAUDE_MAX_TOKENS = 1024
CLAUDE_TEMPERATURE = 0.0               # deterministic, factual, important for compliance

# If no Anthropic key is present, the answerer falls back to an extractive
# response built purely from retrieved passages. This means the whole RAG
# pipeline (ingest → embed → retrieve → cite) is still demonstrable offline.
