# Corrective RAG (CRAG) with LangGraph

A **self-correcting** Retrieval-Augmented Generation system. Instead of trusting whatever the vector store returns, it **grades every retrieved document**, throws away irrelevant ones, and — when its own knowledge base is not good enough — **rewrites the question and searches the web** before answering. The workflow is built as a **LangGraph state graph** and runs fully locally with **Ollama** and **Chroma**.

> Course: Tools and Techniques for Data Science (MS Data Science, ITU Lahore)
> Author: Muhammad Hamza Khalid (MSDS26008)

## The idea

Standard RAG fails silently: if retrieval returns the wrong chunks, the LLM still answers, often by guessing. Corrective RAG (Yan et al., 2024) adds an **evaluator** after retrieval and acts on its verdict:

| Verdict | Condition (this implementation) | Action |
|---|---|---|
| **Correct** | at least 50% of retrieved chunks are relevant | Keep only the relevant chunks, answer from them |
| **Ambiguous** | some, but fewer than 50%, are relevant | Keep the relevant chunks **and** add web results |
| **Incorrect** | no chunk is relevant | Discard all chunks, answer from web results |

Removing irrelevant chunks before generation is the paper's **knowledge refinement** step. The paper uses a fine-tuned T5 model as evaluator; here a local LLM grades each chunk with a yes/no prompt.

## Architecture

```mermaid
flowchart TD
    S([START]) --> R[retrieve<br/>Chroma top-4 chunks]
    R --> G{{"grade_documents<br/>LLM grades each chunk: yes / no"}}
    G -- "correct" --> GEN[generate<br/>answer with citations]
    G -- "ambiguous / incorrect" --> T[transform_query<br/>LLM rewrites for web search]
    T --> W[web_search<br/>DuckDuckGo top-3]
    W --> GEN
    GEN --> E([END])
```

The exact graph exported from the code is in [`docs/graph.mmd`](docs/graph.mmd) (`python ask.py --save-graph`).

### Indexing pipeline

```mermaid
flowchart LR
    A[PDF / TXT / MD] --> B[pypdf<br/>page text + metadata]
    B --> C[RecursiveCharacterTextSplitter<br/>1000 chars, 200 overlap]
    C --> D[OllamaEmbeddings<br/>nomic-embed-text]
    D --> E[(Chroma<br/>persistent vector store)]
```

### Graph state

Every node reads and updates one shared state (`crag/graph.py`):

| Field | Meaning |
|---|---|
| `question` | the user's question |
| `documents` | chunks (and later web results) passed to the generator |
| `grades` | yes/no for each retrieved chunk |
| `verdict` | correct, ambiguous or incorrect |
| `search_query` | rewritten web query |
| `generation` | final answer |
| `steps` | trace of the path taken, printed for every question |

## Project structure

```
corrective-rag/
├── crag/
│   ├── config.py       # settings (models, k, thresholds), overridable by env vars
│   ├── components.py   # ChatOllama, OllamaEmbeddings, Chroma
│   ├── ingest.py       # load → split → embed → store
│   ├── prompts.py      # grader, query-rewriter and generator prompts
│   ├── websearch.py    # DuckDuckGo search (no API key)
│   └── graph.py        # the LangGraph workflow
├── data/download_papers.py   # downloads 11 RAG papers from arXiv
├── docs/graph.mmd      # graph exported from LangGraph
├── ingest.py           # step 1: build the vector store
├── ask.py              # step 2: ask questions, see the path taken
├── tests/test_graph.py # offline tests for all three routes
└── requirements.txt
```

## Setup

**Requirements:** Python 3.10+ and [Ollama](https://ollama.com). Everything runs locally and for free; internet is only needed for the optional web search.

```bash
git clone https://github.com/mhamzakhalid2279/corrective-rag.git
cd corrective-rag
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

ollama pull llama3.2           # LLM: grader, rewriter and generator
ollama pull nomic-embed-text   # embedding model
```

## Usage

**1. Get documents** (or put your own PDFs in `data/papers/`):

```bash
python data/download_papers.py
```

**2. Build the vector store:**

```bash
python ingest.py --docs data/papers          # add --reset to rebuild from scratch
```

**3. Ask questions.** Each answer is preceded by the path the graph took:

```bash
python ask.py "How does Self-RAG decide when to retrieve?"
python ask.py "What is the capital of Australia?"      # not in the papers -> web search
python ask.py "What does CRAG do with ambiguous documents?" --no-web
python ask.py                                          # interactive mode
```

For a question the papers can answer, the trace looks like `retrieve → grade (correct) → generate`. For a question outside the collection, it looks like `retrieve → grade (incorrect) → rewrite → web_search → generate`, and sources are labelled `[W1]`, `[W2]`.

### Configuration

Change models or settings with environment variables, or edit `crag/config.py`:

| Variable / setting | Default | Meaning |
|---|---|---|
| `CRAG_LLM` | `llama3.2` | Ollama chat model (e.g. `qwen2.5:7b`, `mistral`) |
| `CRAG_EMBED` | `nomic-embed-text` | Ollama embedding model |
| `CRAG_DB` | `chroma_db` | vector store folder |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server |
| `top_k` | 4 | chunks retrieved |
| `correct_threshold` | 0.5 | share of relevant chunks needed to skip web search |
| `web_results` | 3 | web results added |

## Tests

The tests replace Ollama and the web with rule-based fakes, so they run offline in about a second:

```bash
pytest -q
```

They check each route (correct, ambiguous, incorrect), that irrelevant chunks are removed, that web search is only called when needed, the `--no-web` behaviour, citation labels, and indexing into Chroma.

## Dependencies

| Package | Used for |
|---|---|
| `langgraph` | the state graph: nodes, conditional edges, shared state |
| `langchain-core`, `langchain-text-splitters` | documents, prompts, recursive chunking |
| `langchain-ollama` | local chat and embedding models through Ollama |
| `langchain-chroma` | persistent vector store |
| `pypdf` | PDF text extraction |
| `ddgs` | DuckDuckGo web search without an API key |

## Comparison with the Hybrid RAG repository

| | Hybrid RAG | Corrective RAG (this repo) |
|---|---|---|
| Focus | Better **retrieval** (BM25 + dense + re-ranker) | Better **decisions** after retrieval |
| Flow | Fixed linear pipeline | Graph with a conditional branch |
| Built with | Plain Python, rank_bm25, sentence-transformers | LangChain + LangGraph + Chroma |
| Missing knowledge | Says it cannot find the answer | Falls back to web search |

## Limitations

- Grading costs one LLM call per retrieved chunk, so answers are slower than plain RAG; a small model or a cross-encoder could replace the LLM grader.
- Small local models sometimes grade inconsistently; larger models (e.g. `qwen2.5:7b`) grade more reliably.
- Web results are snippets from public sites and can be wrong; they are always labelled `[W…]` so they can be checked.

## References

- Yan, S.-Q., Gu, J.-C., Zhu, Y., & Ling, Z.-H. (2024). *Corrective Retrieval Augmented Generation*. arXiv:2401.15884.
- Lewis et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS.
- LangGraph documentation: https://langchain-ai.github.io/langgraph/
