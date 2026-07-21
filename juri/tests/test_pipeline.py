"""Smoke tests: prove the pipeline ingests, retrieves, and cites."""
from juri.rag import JuriRAG


def test_build_and_retrieve():
    rag = JuriRAG()
    n = rag.build_index(persist=False)
    assert n > 0, "should index at least one chunk"

    retrieved = rag.retrieve("How many vacation days do I get?")
    assert retrieved, "should retrieve at least one relevant chunk"
    top_source = retrieved[0][0].source
    assert top_source == "vacation_policy.md", f"expected vacation policy, got {top_source}"


def test_answer_has_sources():
    rag = JuriRAG()
    rag.build_index(persist=False)
    ans = rag.answer("What is the pension contribution?")
    assert ans.sources, "answer must carry traceable sources"
    assert any("benefits" in s["source"] for s in ans.sources)


def test_structured_mode_has_structure():
    rag = JuriRAG()
    rag.build_index(persist=False)
    ans = rag.answer("How many vacation days do I get?", mode="structured")
    assert ans.mode == "structured"
    assert "FINDINGS" in ans.text
    assert ans.sources


def test_langchain_retriever_optional():
    """LangChain path either works or degrades gracefully, never crashes import."""
    from juri.rag import langchain_available, build_langchain_retriever
    rag = JuriRAG()
    rag.build_index(persist=False)
    if langchain_available():
        r = build_langchain_retriever(rag)
        docs = r.invoke("vacation days")
        assert docs and docs[0].metadata["source"]
    else:
        import pytest
        with pytest.raises(ImportError):
            build_langchain_retriever(rag)
