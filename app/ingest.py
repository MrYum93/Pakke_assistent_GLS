"""Ingest pipeline: markdown files -> chunks -> embeddings -> Chroma index.

Run it with:  .venv\\Scripts\\python.exe scripts\\ingest.py
Re-run it whenever a file in data/docs changes.
"""

import shutil
import time
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from app.config import get_embeddings, get_settings

COLLECTION = "parcel_faq"

# Our sections are short (300-600 characters), so most sections become exactly one chunk.
# The size splitter only kicks in for long sections. Overlap keeps a sentence that is cut
# in half readable in both neighbouring chunks.
CHUNK_SIZE = 600
CHUNK_OVERLAP = 80


def load_documents(docs_dir: Path) -> list[Document]:
    """Read every .md file. The file name becomes the 'source' we cite in answers."""
    return [
        Document(page_content=path.read_text(encoding="utf-8"), metadata={"source": path.name})
        for path in sorted(docs_dir.glob("*.md"))
    ]


def split_documents(
    docs: list[Document], chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP
) -> list[Document]:
    """Split on markdown headings first (one chunk per topic), then on size if needed.

    Each chunk gets a 'contextual header' ("Returns > Refunds") prepended. Without it, a chunk
    like "It is valid for 14 days" loses what "it" is, and both embedding and LLM suffer.
    """
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "title"), ("##", "section")], strip_headers=True
    )
    size_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    chunks: list[Document] = []
    for doc in docs:
        source = doc.metadata["source"]
        n = 0
        for part in header_splitter.split_text(doc.page_content):
            title = part.metadata.get("title", "")
            section = part.metadata.get("section", "")
            # Text before the first '##' is the same disclaimer in every file. Indexing it would
            # give 10 near-identical chunks that match almost any query and push out real answers.
            if not section:
                continue
            for piece in size_splitter.split_text(part.page_content):
                chunks.append(
                    Document(
                        page_content=f"{title} > {section}\n\n{piece}",
                        metadata={"source": source, "title": title, "section": section, "chunk_id": f"{source}:{n}"},
                    )
                )
                n += 1
    return chunks


def build_index(chunks: list[Document]) -> Chroma:
    """Rebuild the index from scratch, so deleted or edited text never lingers."""
    chroma_dir = get_settings().chroma_dir
    if chroma_dir.exists():
        shutil.rmtree(chroma_dir)
    return Chroma.from_documents(
        chunks,
        embedding=get_embeddings(),
        ids=[c.metadata["chunk_id"] for c in chunks],
        collection_name=COLLECTION,
        persist_directory=str(chroma_dir),
        # Cosine distance: compares direction of vectors, not length. Standard for text embeddings.
        collection_metadata={"hnsw:space": "cosine"},
    )


def main() -> None:
    docs = load_documents(get_settings().docs_dir)
    chunks = split_documents(docs)
    lengths = [len(c.page_content) for c in chunks]
    print(f"Documents: {len(docs)}")
    print(f"Chunks:    {len(chunks)}  (min {min(lengths)}, avg {sum(lengths) // len(lengths)}, max {max(lengths)} chars)")

    t = time.perf_counter()
    store = build_index(chunks)
    print(f"Indexed:   {store._collection.count()} vectors in {time.perf_counter() - t:.1f}s")
    print(f"\nExample chunk ({chunks[0].metadata['chunk_id']}):\n{'-' * 40}\n{chunks[0].page_content}")


if __name__ == "__main__":
    main()
