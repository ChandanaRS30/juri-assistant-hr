"""
Juri web app (FastAPI).

    uvicorn app:app --reload
    # then open http://localhost:8000

Endpoints:
    GET  /              -> the chat UI (with voice input/output + answer modes)
    GET  /api/info      -> pipeline status
    POST /api/ask       -> {question, mode} -> {answer, sources, backend, mode}
"""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from juri.rag import JuriRAG

app = FastAPI(title="Juri RAG HR Assistant")

rag = JuriRAG()
rag.ensure_index()


class AskRequest(BaseModel):
    question: str
    mode: str = "conversational"   # or "structured"


@app.get("/api/info")
def info() -> dict:
    return rag.info


@app.post("/api/ask")
def ask(req: AskRequest) -> dict:
    result = rag.answer(req.question, mode=req.mode)
    return {
        "answer": result.text,
        "sources": result.sources,
        "backend": result.backend,
        "mode": result.mode,
    }


@app.get("/")
def index() -> FileResponse:
    return FileResponse("static/index.html")


app.mount("/static", StaticFiles(directory="static"), name="static")
