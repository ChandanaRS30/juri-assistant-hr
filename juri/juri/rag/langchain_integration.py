"""
Optional LangChain integration.

Juri's core pipeline is deliberately framework-free so every RAG stage is visible
and easy to reason about. This module adds an OPTIONAL LangChain layer on top of
the same components, for environments where a LangChain-native interface is
preferred (e.g. to slot Juri into an existing LangChain application).

It exposes Juri's retriever as a `langchain_core.retrievers.BaseRetriever`, so
Juri can be used anywhere a LangChain retriever is expected. If LangChain is not
installed, importing this module raises a clear message and the rest of Juri is
unaffected.

Enable it by installing the extra:  pip install langchain-core
"""
from __future__ import annotations

from typing import List

try:
    from langchain_core.documents import Document
    from langchain_core.retrievers import BaseRetriever
    from langchain_core.callbacks import CallbackManagerForRetrieverRun
    _LANGCHAIN_AVAILABLE = True
except Exception:  # pragma: no cover - only when langchain not installed
    _LANGCHAIN_AVAILABLE = False
    Document = object          # type: ignore
    BaseRetriever = object     # type: ignore


def langchain_available() -> bool:
    return _LANGCHAIN_AVAILABLE


if _LANGCHAIN_AVAILABLE:

    class JuriLangChainRetriever(BaseRetriever):
        """Adapts Juri's vector search into a LangChain retriever.

        Every retrieved chunk becomes a LangChain `Document` whose metadata
        carries the source and section, so citations/traceability survive the
        hand-off to any LangChain chain.
        """

        rag: object  # a JuriRAG instance

        def _get_relevant_documents(
            self, query: str, *, run_manager: "CallbackManagerForRetrieverRun" = None
        ) -> List["Document"]:
            hits = self.rag.retrieve(query)
            docs: List[Document] = []
            for chunk, score in hits:
                docs.append(
                    Document(
                        page_content=chunk.text,
                        metadata={
                            "source": chunk.source,
                            "section": chunk.section,
                            "citation": chunk.citation,
                            "score": float(score),
                        },
                    )
                )
            return docs

    def build_langchain_retriever(rag) -> "JuriLangChainRetriever":
        """Wrap a JuriRAG instance as a LangChain retriever."""
        return JuriLangChainRetriever(rag=rag)

else:

    def build_langchain_retriever(rag):  # type: ignore
        raise ImportError(
            "LangChain is not installed. Run `pip install langchain-core` to use "
            "the LangChain retriever. Juri's core pipeline works without it."
        )
