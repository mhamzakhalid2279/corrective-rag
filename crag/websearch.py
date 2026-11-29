"""Free web search with DuckDuckGo (no API key). Returns LangChain Documents."""
from langchain_core.documents import Document


def duckduckgo_search(query: str, max_results: int = 3) -> list[Document]:
    try:
        from ddgs import DDGS
    except ImportError:                        # older package name
        from duckduckgo_search import DDGS
    try:
        results = DDGS().text(query, max_results=max_results) or []
    except Exception as e:                     # network error, rate limit, offline
        print(f"  (web search failed: {e})")
        return []
    return [Document(page_content=f"{r.get('title', '')}\n{r.get('body', '')}",
                     metadata={"source": r.get("href", "web"), "web": True}) for r in results]
