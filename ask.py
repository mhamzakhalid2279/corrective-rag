"""Step 2: ask questions. Shows the path the Corrective RAG graph takes for each question."""
import argparse

from crag.components import get_llm, get_vectorstore
from crag.config import SETTINGS
from crag.graph import build_graph
from crag.websearch import duckduckgo_search

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("question", nargs="?", help="question (omit for interactive mode)")
p.add_argument("--no-web", action="store_true", help="never fall back to web search")
p.add_argument("--save-graph", action="store_true", help="write the graph diagram to docs/graph.mmd and exit")
a = p.parse_args()

retriever = get_vectorstore().as_retriever(search_kwargs={"k": SETTINGS.top_k})
app = build_graph(get_llm(), retriever, duckduckgo_search, SETTINGS.correct_threshold,
                  SETTINGS.web_results, use_web=not a.no_web)

if a.save_graph:
    with open("docs/graph.mmd", "w") as f:
        f.write(app.get_graph().draw_mermaid())
    raise SystemExit("Saved docs/graph.mmd")


def run(q: str):
    result = app.invoke({"question": q, "steps": []})
    print("\nPath taken:")
    for s in result["steps"]:
        print("  ->", s)
    print("\nAnswer:\n" + result["generation"])
    print("\nSources:")
    kb = web = 0
    for d in result["documents"]:
        if d.metadata.get("web"):
            web += 1
            print(f"  [W{web}] {d.metadata['source']}")
        else:
            kb += 1
            print(f"  [{kb}] {d.metadata['source']} p.{d.metadata.get('page')}")


if a.question:
    run(a.question)
else:
    while (q := input("\nQuestion (blank to quit): ").strip()):
        run(q)
