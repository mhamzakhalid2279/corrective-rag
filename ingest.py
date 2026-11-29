"""Load PDFs/TXT/MD, split them into overlapping chunks and store them in Chroma."""
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


def load_documents(folder: str) -> list[Document]:
    docs: list[Document] = []
    for path in sorted(Path(folder).rglob("*")):
        if path.suffix.lower() == ".pdf":
            for i, page in enumerate(PdfReader(str(path)).pages, start=1):
                text = (page.extract_text() or "").strip()
                if text:
                    docs.append(Document(page_content=text, metadata={"source": path.name, "page": i}))
        elif path.suffix.lower() in {".txt", ".md"}:
            text = path.read_text(encoding="utf-8", errors="ignore").strip()
            if text:
                docs.append(Document(page_content=text, metadata={"source": path.name, "page": 1}))
    return docs


def split_documents(docs: list[Document], chunk_size: int = 1000, overlap: int = 200) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap,
                                              separators=["\n\n", "\n", ". ", " ", ""])
    chunks = [c for c in splitter.split_documents(docs) if len(c.page_content) >= 40]
    for i, c in enumerate(chunks):
        c.metadata["chunk_id"] = i
    return chunks


def index_documents(folder: str, vectorstore, chunk_size: int = 1000, overlap: int = 200,
                    batch_size: int = 64) -> int:
    docs = load_documents(folder)
    if not docs:
        raise SystemExit(f"No .pdf/.txt/.md files with text found in {folder}")
    chunks = split_documents(docs, chunk_size, overlap)
    for start in range(0, len(chunks), batch_size):
        vectorstore.add_documents(chunks[start:start + batch_size])
    print(f"Indexed {len(docs)} pages -> {len(chunks)} chunks from "
          f"{len({d.metadata['source'] for d in docs})} files")
    return len(chunks)
