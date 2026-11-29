"""Offline tests for the Corrective RAG graph using rule-based fake models (no Ollama, no internet)."""
import sys
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crag.graph import build_graph, format_context
from crag.ingest import index_documents, split_documents


class RuleLLM:
    """Says a document is relevant if it shares a keyword with the question; echoes other prompts."""
    def __init__(self, keywords):
        self.keywords = keywords

    def invoke(self, prompt):
        if prompt.startswith("You are grading"):
            doc = prompt.split("Document:")[1].lower()
            return AIMessage(content="yes" if any(k in doc for k in self.keywords) else "no")
        if prompt.startswith("Rewrite the question"):
            return AIMessage(content="transformer attention heads count")
        return AIMessage(content="ANSWER citing " + ("[W1]" if "[W1] (" in prompt else "[1]"))


class ListRetriever:
    def __init__(self, docs):
        self.docs = docs

    def invoke(self, query):
        return self.docs


WEB_CALLS = []


def fake_web(query, n):
    WEB_CALLS.append(query)
    return [Document(page_content="Web result about " + query, metadata={"source": "https://example.org", "web": True})]


KB = [Document(page_content="The Transformer uses 8 attention heads.", metadata={"source": "attention.pdf", "page": 5}),
      Document(page_content="Multi-head attention runs heads in parallel.", metadata={"source": "attention.pdf", "page": 4}),
      Document(page_content="BLEU measures translation quality.", metadata={"source": "attention.pdf", "page": 8})]


def run(keywords, use_web=True):
    WEB_CALLS.clear()
    app = build_graph(RuleLLM(keywords), ListRetriever(KB), fake_web, 0.5, 3, use_web)
    return app.invoke({"question": "How many attention heads?", "steps": []})


def test_correct_route_skips_web_and_refines():
    out = run(["attention"])                     # 2 of 3 docs relevant -> correct
    assert out["verdict"] == "correct" and WEB_CALLS == []
    assert len(out["documents"]) == 2            # irrelevant BLEU doc removed
    assert out["generation"].endswith("[1]")


def test_ambiguous_route_combines_kb_and_web():
    out = run(["8 attention heads"])             # 1 of 3 relevant -> ambiguous
    assert out["verdict"] == "ambiguous" and len(WEB_CALLS) == 1
    assert WEB_CALLS[0] == "transformer attention heads count"
    assert [d.metadata.get("web", False) for d in out["documents"]] == [False, True]


def test_incorrect_route_uses_web_only():
    out = run(["photosynthesis"])                # nothing relevant -> incorrect
    assert out["verdict"] == "incorrect"
    assert all(d.metadata.get("web") for d in out["documents"])
    assert "[W1]" in out["generation"]
    assert [s.split(":")[0] for s in out["steps"]] == ["retrieve", "grade", "rewrite", "web_search", "generate"]


def test_no_web_flag_never_searches():
    out = run(["photosynthesis"], use_web=False)
    assert WEB_CALLS == [] and "could not find" in out["generation"]


def test_format_context_labels():
    ctx = format_context([KB[0], Document(page_content="x", metadata={"source": "https://a.b", "web": True})])
    assert ctx.startswith("[1] (attention.pdf, p.5)") and "[W1] (https://a.b)" in ctx


def test_chroma_ingest_and_retrieve(tmp_path):
    from langchain_chroma import Chroma
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "notes.txt").write_text("Retrieval augmented generation grounds answers in documents. " * 40)
    vs = Chroma(collection_name="papers", persist_directory=str(tmp_path / "db"),
                embedding_function=DeterministicFakeEmbedding(size=64))
    n = index_documents(str(docs_dir), vs, chunk_size=300, overlap=50)
    assert n > 3 and vs._collection.count() == n
    hits = vs.as_retriever(search_kwargs={"k": 2}).invoke("retrieval")
    assert len(hits) == 2 and hits[0].metadata["source"] == "notes.txt"


def test_split_keeps_metadata():
    chunks = split_documents([Document(page_content="word " * 600, metadata={"source": "a.pdf", "page": 2})], 500, 100)
    assert len(chunks) > 3 and all(c.metadata["page"] == 2 for c in chunks)
