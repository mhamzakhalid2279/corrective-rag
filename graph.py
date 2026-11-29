"""Corrective RAG as a LangGraph state graph.

retrieve -> grade_documents --correct-------------------------------> generate -> END
                            \--ambiguous / incorrect--> transform_query -> web_search -> generate

Follows the idea of Yan et al. (2024), "Corrective Retrieval Augmented Generation": a lightweight
evaluator judges the retrieved documents; irrelevant ones are dropped (knowledge refinement) and,
when internal knowledge is insufficient, the query is rewritten and the web is searched.
Here an LLM acts as the evaluator instead of the paper's fine-tuned T5 model.
"""
from typing import Callable, TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from . import prompts


class CragState(TypedDict, total=False):
    question: str
    documents: list[Document]        # documents passed to the generator
    grades: list[str]                # "yes"/"no" per retrieved document
    verdict: str                     # correct | ambiguous | incorrect
    search_query: str
    generation: str
    steps: list[str]                 # trace of nodes visited, for explanation


def _text(response) -> str:
    return getattr(response, "content", str(response)).strip()


def _is_yes(answer: str) -> bool:
    first = answer.strip().lower().lstrip("\"'*`").split()
    return bool(first) and first[0].startswith("yes")


def format_context(docs: list[Document]) -> str:
    lines, web_n, kb_n = [], 0, 0
    for d in docs:
        if d.metadata.get("web"):
            web_n += 1
            label = f"[W{web_n}] ({d.metadata.get('source')})"
        else:
            kb_n += 1
            label = f"[{kb_n}] ({d.metadata.get('source')}, p.{d.metadata.get('page', '?')})"
        lines.append(f"{label}\n{d.page_content}")
    return "\n\n".join(lines)


def build_graph(llm, retriever, web_search: Callable[[str, int], list[Document]],
                correct_threshold: float = 0.5, web_results: int = 3, use_web: bool = True):
    """Assemble the graph. Dependencies are injected so tests can use fake models."""

    def retrieve(state: CragState) -> CragState:
        docs = retriever.invoke(state["question"])
        return {"documents": docs, "steps": state.get("steps", []) + [f"retrieve: {len(docs)} docs"]}

    def grade_documents(state: CragState) -> CragState:
        docs, grades, kept = state["documents"], [], []
        for d in docs:
            reply = _text(llm.invoke(prompts.GRADER.format(question=state["question"], document=d.page_content)))
            grades.append("yes" if _is_yes(reply) else "no")
            if grades[-1] == "yes":
                kept.append(d)                          # knowledge refinement: drop irrelevant docs
        share = len(kept) / len(docs) if docs else 0.0
        verdict = "correct" if docs and share >= correct_threshold else ("ambiguous" if kept else "incorrect")
        if not use_web:
            verdict = "correct"
        step = f"grade: {len(kept)}/{len(docs)} relevant -> {verdict}"
        return {"documents": kept, "grades": grades, "verdict": verdict, "steps": state["steps"] + [step]}

    def transform_query(state: CragState) -> CragState:
        query = _text(llm.invoke(prompts.REWRITER.format(question=state["question"]))).strip("\"' \n")
        query = query.splitlines()[0] if query else state["question"]
        return {"search_query": query, "steps": state["steps"] + [f"rewrite: {query!r}"]}

    def web_search_node(state: CragState) -> CragState:
        results = web_search(state.get("search_query") or state["question"], web_results)
        docs = state["documents"] + results            # ambiguous keeps relevant KB docs; incorrect has none left
        return {"documents": docs, "steps": state["steps"] + [f"web_search: {len(results)} results"]}

    def generate(state: CragState) -> CragState:
        docs = state["documents"]
        if not docs:
            answer = "I could not find relevant information in the documents or on the web."
        else:
            answer = _text(llm.invoke(prompts.GENERATOR.format(context=format_context(docs),
                                                               question=state["question"])))
        return {"generation": answer, "steps": state["steps"] + ["generate"]}

    def route(state: CragState) -> str:
        return "generate" if state["verdict"] == "correct" else "transform_query"

    g = StateGraph(CragState)
    g.add_node("retrieve", retrieve)
    g.add_node("grade_documents", grade_documents)
    g.add_node("transform_query", transform_query)
    g.add_node("web_search", web_search_node)
    g.add_node("generate", generate)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "grade_documents")
    g.add_conditional_edges("grade_documents", route,
                            {"generate": "generate", "transform_query": "transform_query"})
    g.add_edge("transform_query", "web_search")
    g.add_edge("web_search", "generate")
    g.add_edge("generate", END)
    return g.compile()
