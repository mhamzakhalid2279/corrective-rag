"""All settings in one place. Override any of them with environment variables."""
import os
from dataclasses import dataclass


@dataclass
class Settings:
    llm_model: str = os.getenv("CRAG_LLM", "llama3.2")
    embed_model: str = os.getenv("CRAG_EMBED", "nomic-embed-text")
    ollama_url: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    persist_dir: str = os.getenv("CRAG_DB", "chroma_db")
    collection: str = "papers"
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 4                 # documents retrieved from the vector store
    web_results: int = 3           # results fetched by web search
    correct_threshold: float = 0.5 # share of relevant docs needed to skip web search


SETTINGS = Settings()
