"""Step 1: index documents into a persistent Chroma vector store using Ollama embeddings."""
import argparse
import shutil

from crag.components import get_vectorstore
from crag.config import SETTINGS
from crag.ingest import index_documents

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--docs", default="data/papers")
p.add_argument("--reset", action="store_true", help="delete the existing vector store first")
a = p.parse_args()
if a.reset:
    shutil.rmtree(SETTINGS.persist_dir, ignore_errors=True)
index_documents(a.docs, get_vectorstore(), SETTINGS.chunk_size, SETTINGS.chunk_overlap)
