"""LLM, embedding model and vector store, all served locally (Ollama + Chroma)."""
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings

from .config import SETTINGS, Settings


def get_llm(s: Settings = SETTINGS) -> ChatOllama:
    return ChatOllama(model=s.llm_model, base_url=s.ollama_url, temperature=0)


def get_embeddings(s: Settings = SETTINGS) -> OllamaEmbeddings:
    return OllamaEmbeddings(model=s.embed_model, base_url=s.ollama_url)


def get_vectorstore(s: Settings = SETTINGS, embeddings=None) -> Chroma:
    return Chroma(collection_name=s.collection, persist_directory=s.persist_dir,
                  embedding_function=embeddings or get_embeddings(s))
