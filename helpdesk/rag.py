from io import BytesIO
from pathlib import Path

from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)


def add_document(store: InMemoryVectorStore, name: str, data: bytes) -> int:
    """Chunk and index one .txt, .md or .pdf file. Returns the chunk count."""
    if name.lower().endswith(".pdf"):
        from pypdf import PdfReader
        text = "\n".join(p.extract_text() or "" for p in PdfReader(BytesIO(data)).pages)
    else:
        text = data.decode("utf-8", errors="ignore")
    chunks = splitter.split_text(text)
    if chunks:
        store.add_texts(chunks, metadatas=[{"source": name}] * len(chunks))
    return len(chunks)


def load_folder(store: InMemoryVectorStore, folder: str) -> None:
    for path in Path(folder).glob("*.md"):
        add_document(store, path.name, path.read_bytes())
