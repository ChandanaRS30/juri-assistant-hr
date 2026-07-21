"""
Command-line demo for Juri.

    python cli.py --build            # (re)build the vector index
    python cli.py "How many vacation days do I get?"
    python cli.py                    # interactive loop

Useful in an interview: it shows the whole RAG flow with retrieved sources
printed alongside the answer, so you can point at each stage as it runs.
"""
from __future__ import annotations

import sys

from juri.rag import JuriRAG


def _print_answer(rag: JuriRAG, question: str, mode: str = "conversational") -> None:
    result = rag.answer(question, mode=mode)
    print("\n" + "=" * 70)
    print(f"Q: {question}")
    print("=" * 70)
    print(f"\n{result.text}\n")
    if result.sources:
        print("-" * 70)
        print("Sources (traceability):")
        for s in result.sources:
            print(f"  [{s['n']}] {s['citation']}  (similarity {s['score']})")
    print(f"\n[generation backend: {result.backend}]")


def main() -> None:
    args = sys.argv[1:]

    mode = "conversational"
    if "--structured" in args:
        mode = "structured"
        args = [a for a in args if a != "--structured"]

    rag = JuriRAG()
    if "--build" in args:
        n = rag.build_index()
        print(f"Indexed {n} chunks. Embedding backend: {rag.embedder.backend}")
        args = [a for a in args if a != "--build"]
        if not args:
            return
    else:
        rag.ensure_index()

    print(f"Juri ready: {rag.info}  (mode: {mode})")

    if args:  # one-shot question from the command line
        _print_answer(rag, " ".join(args), mode)
        return

    # interactive loop
    print("Ask Juri a question (empty line to quit).")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        _print_answer(rag, q, mode)


if __name__ == "__main__":
    main()
