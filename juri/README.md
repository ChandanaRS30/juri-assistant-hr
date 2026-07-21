# Juri, RAG-based HR Assistant

Juri is a **Retrieval-Augmented Generation (RAG)** assistant that answers employee
HR questions using *only* the organisation's own policy documents, and cites the
exact source of every claim. It is built to make answers **grounded, traceable,
and verifiable**, the properties that matter when an assistant is used for
policy, regulatory, or compliance questions.

Ask *"How many vacation days do I get?"* and Juri retrieves the relevant passages
from the policy set, generates an answer with **Anthropic Claude** using only those
passages, and shows a numbered source list so every statement can be traced back
to a specific document and section.

---

## Why RAG (and not a plain chatbot)

A plain LLM answers from memory and can **hallucinate**, invent a policy that
does not exist. For HR, regulatory, or compliance use that is unacceptable: a
confident wrong answer is worse than no answer. RAG fixes this by making the model
work like an **open-book exam**:

1. **Retrieve** the real passages relevant to the question.
2. **Augment** the prompt with those passages as the only allowed context.
3. **Generate** an answer grounded in them, with a citation for each claim.

The result is an assistant whose every answer is **traceable** to a source you
can open and check.

---

## Architecture

The pipeline is five clear stages, each in its own module so it can be read and
explained independently:

```
 documents            ┌──────────────┐
  (.md / .txt) ──────▶│ 1. ingest    │  load + chunk (with source/section metadata)
                      └──────┬───────┘
                             ▼
                      ┌──────────────┐
                      │ 2. embeddings│  text → meaning vectors
                      └──────┬───────┘
                             ▼
                      ┌──────────────┐
                      │ 3. vector    │  store vectors; cosine similarity search
                      │    store     │
                      └──────┬───────┘
     question ──────────────▶│
                             ▼
                      ┌──────────────┐
                      │ 4. retrieve  │  top-k most relevant chunks
                      └──────┬───────┘
                             ▼
                      ┌──────────────┐
                      │ 5. generate  │  Claude answers using ONLY those chunks,
                      │  (+ cite)    │  with [n] citations → traceable sources
                      └──────────────┘
```

| Stage | Module | Responsibility |
|-------|--------|----------------|
| 1. Ingest | `juri/rag/ingest.py` | Read policy files, split into overlapping chunks, attach `source` + `section` metadata for citations |
| 2. Embeddings | `juri/rag/embeddings.py` | Turn text into meaning-vectors (3 backends, auto-selected) |
| 3. Vector store | `juri/rag/vector_store.py` | Hold vectors; cosine-similarity search; persist to disk |
| 4. Retrieve | `juri/rag/pipeline.py` | Embed the question, fetch the top-k relevant chunks |
| 5. Generate | `juri/rag/generate.py` | Claude produces a grounded, cited answer; returns traceable sources |

`juri/rag/pipeline.py` (`JuriRAG`) wires the five stages together and is the only
object the web app and CLI talk to.

---

## Design choices worth noting

- **Traceability is built in, not bolted on.** Every chunk carries its source
  filename and nearest section heading from ingestion onward, so citations name a
  real, openable location, not just "the documents".
- **Two answer shapes.** A **conversational** mode for employee-facing replies, and
  a **structured** mode that emits a regulation-style, sectioned output
  (Title / Findings with Requirement–Details–Source / Summary) where every point is
  traceable to a cited passage. The structured mode is driven by dedicated prompt
  engineering and is the shape a Compliance Management Plan needs.
- **Voice interaction.** The web UI supports voice input (ask by microphone) and
  voice output (answers read aloud) via the browser Web Speech API.
- **Optional LangChain layer.** The core pipeline is framework-free so every stage
  is visible, but Juri's retriever is also exposed as a native LangChain
  `BaseRetriever` (`juri/rag/langchain_integration.py`) so it can slot into any
  LangChain application. If LangChain isn't installed, the core still runs.
- **Deterministic generation** (`temperature = 0.0`): the same policy question
  gives the same grounded answer, not creative variation.
- **Graceful degradation.** Best available embedding backend is auto-selected, and
  with no Anthropic key Juri still answers *extractively* from retrieved passages
  with citations, so the RAG behaviour is always demonstrable.
- **Swappable vector store.** The flat in-memory store is exact and dependency-free
  for this scale; it sits behind a small interface so it can be replaced with
  FAISS, Chroma, or pgvector in production without touching the rest of the code.

### Embedding backends (auto-selected, best first)

1. **sentence-transformers** (`all-MiniLM-L6-v2`), real neural embeddings. Used
   automatically once the model weights are available (downloaded once).
2. **TF-IDF** (scikit-learn), a classic vector-space model fitted on the corpus.
   Fully offline, no downloads, correct semantic ranking for this corpus.
3. **Hashing**, deterministic bag-of-words fallback so the pipeline never
   hard-fails.

---

## Quick start

```bash
# 1. install (core web app)
pip install -r requirements.txt

# 2. (optional) enable Claude-generated answers
cp .env.example .env        # then paste your ANTHROPIC_API_KEY

# 3a. run the web app
uvicorn app:app --reload
#    open http://localhost:8000

# 3b. or use the command line
python cli.py --build                              # build the index
python cli.py "How many vacation days do I get?"   # conversational answer
python cli.py --structured "How many vacation days do I get?"   # compliance-style
python cli.py                                       # interactive
```

Without an `ANTHROPIC_API_KEY`, Juri runs in extractive-fallback mode: it still
retrieves and cites, it just quotes the retrieved passages instead of having
Claude compose the prose. Add the key to get fully Claude-generated answers.

---

## Project layout

```
juri/
├── app.py                  FastAPI web app (chat UI + JSON API)
├── cli.py                  Command-line demo
├── requirements.txt
├── .env.example
├── juri/
│   ├── config.py           all tunables (chunking, retrieval, model names)
│   └── rag/
│       ├── ingest.py       stage 1, load & chunk documents
│       ├── embeddings.py   stage 2, text → vectors (3 backends)
│       ├── vector_store.py stage 3, store + similarity search
│       ├── generate.py     stage 5, Claude generation + citations (2 modes)
│       ├── langchain_integration.py  optional LangChain retriever
│       └── pipeline.py     stages 4 + orchestration (JuriRAG)
├── data/policies/          sample HR policy documents
├── static/index.html       web UI (shows answers + traceable sources)
└── tests/test_pipeline.py  smoke tests (ingest → retrieve → cite)
```

## Testing

```bash
pip install pytest
python -m pytest tests/ -q
```

The tests verify that ingestion produces chunks, that a vacation question
retrieves the vacation policy, and that every answer carries traceable sources.

---

## From here to a compliance assistant

Juri's HR policies are stand-ins for any regulated document set. Swap the policy
files for the **EU AI Act**, aviation safety regulations, or cybersecurity
standards, extend generation to emit a structured **Compliance Management Plan**
section-by-section (each requirement traced to its source article), and the same
five-stage pipeline becomes a regulatory-compliance assistant. Traceability and
citations, already the core of Juri, are exactly what such a system needs.
