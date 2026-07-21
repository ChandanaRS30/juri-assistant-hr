"""
Stage 5 of the RAG pipeline: GROUNDED GENERATION with CITATIONS.

We take the retrieved chunks and ask Claude to answer using ONLY those chunks,
citing each fact with a [n] marker that maps to a source. This is the heart of
trustworthiness: the model is instructed not to use outside knowledge, and every
claim is traceable to a numbered source.

Two answer shapes are supported:
  - "conversational": a warm, concise employee-facing reply (default).
  - "structured": a regulation-style structured output, a titled answer broken
    into Requirement / Details / Source fields per point. This mirrors the shape
    a Compliance Management Plan needs, where every requirement is traceable to a
    specific clause. Custom prompt engineering drives the structure.

If no Anthropic API key is configured, an extractive fallback assembles the
answer directly from retrieved passages so citation/traceability still works
offline.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from ..config import (
    ANTHROPIC_API_KEY,
    CLAUDE_MODEL,
    CLAUDE_MAX_TOKENS,
    CLAUDE_TEMPERATURE,
)
from .ingest import Chunk


# --- Prompt engineering ----------------------------------------------------
# Two carefully worded system prompts. Both forbid outside knowledge and force
# [n] citations; they differ in the OUTPUT SHAPE they instruct Claude to produce.

CONVERSATIONAL_PROMPT = """You are Juri, an HR assistant. You answer employee \
questions about HR policies STRICTLY using the provided context passages.

Rules:
1. Use ONLY the information in the numbered context passages. Never use outside \
knowledge or assumptions.
2. After every sentence that uses a passage, cite it with its number in square \
brackets, e.g. [1] or [2][3].
3. If the context does not contain the answer, say clearly that the provided \
policy documents do not cover it, and suggest contacting HR. Do NOT guess.
4. Be warm, clear and concise. Answer in the language of the question."""

STRUCTURED_PROMPT = """You are Juri, a compliance-style policy assistant. Using \
STRICTLY the numbered context passages, produce a structured, traceable answer.

Rules:
1. Use ONLY the numbered context passages. Never use outside knowledge. If the \
answer is not present, state that explicitly rather than guessing.
2. Output in this exact structure:

TITLE: <one-line summary of the question topic>

FINDINGS:
1. Requirement: <the rule or entitlement, stated precisely>
   Details: <supporting detail, figures, conditions>
   Source: [<n>] <source citation>
2. Requirement: ...
   Details: ...
   Source: [<n>] ...

SUMMARY: <2-3 sentence plain-language summary for the reader>

3. Every Requirement and Detail MUST carry a [n] citation to the passage it came \
from. Never state anything not traceable to a passage.
4. Keep it precise and formal, as if drafting a section of a compliance plan."""


@dataclass
class Answer:
    text: str
    sources: List[dict]
    backend: str
    mode: str = "conversational"


def _format_context(retrieved: List[Tuple[Chunk, float]]) -> Tuple[str, List[dict]]:
    lines, sources = [], []
    for i, (chunk, score) in enumerate(retrieved, start=1):
        lines.append(f"[{i}] (from {chunk.citation})\n{chunk.text}")
        sources.append(
            {
                "n": i,
                "citation": chunk.citation,
                "source": chunk.source,
                "section": chunk.section,
                "score": round(float(score), 3),
            }
        )
    return "\n\n".join(lines), sources


def generate_answer(
    question: str,
    retrieved: List[Tuple[Chunk, float]],
    mode: str = "conversational",
) -> Answer:
    """
    Generate a grounded, cited answer.

    mode="conversational" -> warm employee-facing reply
    mode="structured"     -> regulation-style structured output (compliance shape)
    """
    context, sources = _format_context(retrieved)

    if not retrieved:
        return Answer(
            text="I couldn't find anything about that in the HR policy documents "
            "I have access to. Please reach out to the HR team directly.",
            sources=[],
            backend="no-context",
            mode=mode,
        )

    system_prompt = STRUCTURED_PROMPT if mode == "structured" else CONVERSATIONAL_PROMPT

    if ANTHROPIC_API_KEY:
        try:
            import anthropic  # type: ignore

            client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
            user_prompt = (
                f"Context passages:\n\n{context}\n\n"
                f"Question: {question}\n\n"
                f"Answer using only the passages above, with [n] citations."
            )
            resp = client.messages.create(
                model=CLAUDE_MODEL,
                max_tokens=CLAUDE_MAX_TOKENS,
                temperature=CLAUDE_TEMPERATURE,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
            text = "".join(
                b.text for b in resp.content if getattr(b, "type", "") == "text"
            )
            return Answer(text=text.strip(), sources=sources, backend="claude", mode=mode)
        except Exception as exc:
            fallback = _extractive_answer(question, retrieved, sources, mode)
            fallback.text += f"\n\n(Note: Claude call unavailable; showing retrieved evidence. {exc})"
            return fallback

    return _extractive_answer(question, retrieved, sources, mode)


def _clean(text: str) -> str:
    """Strip Markdown heading markers so fallback answers read as plain prose."""
    import re
    lines = []
    for line in text.splitlines():
        line = re.sub(r"^#{1,6}\s*", "", line)  # drop leading # heading markers
        lines.append(line)
    return " ".join(l.strip() for l in lines if l.strip())


def _extractive_answer(
    question: str,
    retrieved: List[Tuple[Chunk, float]],
    sources: List[dict],
    mode: str = "conversational",
) -> Answer:
    """Assemble an answer straight from retrieved passages, with citations."""
    top = retrieved[: min(3, len(retrieved))]

    if mode == "structured":
        lines = [f"TITLE: {question.strip().rstrip('?')}", "", "FINDINGS:"]
        for i, (chunk, _) in enumerate(top, start=1):
            snippet = _clean(chunk.text)
            if len(snippet) > 220:
                snippet = snippet[:220].rsplit(" ", 1)[0] + "…"
            lines.append(f"{i}. Requirement: {snippet} [{i}]")
            lines.append(f"   Source: [{i}] {chunk.citation}")
        lines.append("")
        lines.append(
            "SUMMARY: The above findings are drawn directly from the indexed "
            "policy documents; each is traceable to its cited source."
        )
        return Answer(text="\n".join(lines), sources=sources, backend="extractive-fallback", mode=mode)

    parts = []
    for i, (chunk, _) in enumerate(top[:2], start=1):
        snippet = _clean(chunk.text)
        if len(snippet) > 400:
            snippet = snippet[:400].rsplit(" ", 1)[0] + "…"
        parts.append(f"{snippet} [{i}]")
    text = "Based on the HR policy documents, here is the most relevant information:\n\n" + "\n\n".join(parts)
    return Answer(text=text, sources=sources, backend="extractive-fallback", mode=mode)
