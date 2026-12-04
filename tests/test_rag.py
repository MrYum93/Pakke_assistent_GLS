"""Fast tests for the RAG building blocks. No API key or network needed."""

from app.config import ROOT
from app.ingest import CHUNK_SIZE, load_documents, split_documents
from app.retriever import reciprocal_rank_fusion, tokenize

DOCS_DIR = ROOT / "data" / "docs"


def test_every_document_produces_chunks():
    docs = load_documents(DOCS_DIR)
    chunks = split_documents(docs)
    assert len(docs) >= 8
    assert {d.metadata["source"] for d in docs} == {c.metadata["source"] for c in chunks}


def test_chunks_have_header_and_metadata():
    for chunk in split_documents(load_documents(DOCS_DIR)):
        assert chunk.metadata["section"], "every chunk should belong to a ## section"
        assert chunk.page_content.startswith(f"{chunk.metadata['title']} > {chunk.metadata['section']}")


def test_disclaimer_is_not_indexed():
    for chunk in split_documents(load_documents(DOCS_DIR)):
        assert "fictional carrier" not in chunk.page_content


def test_chunk_ids_are_unique():
    ids = [c.metadata["chunk_id"] for c in split_documents(load_documents(DOCS_DIR))]
    assert len(ids) == len(set(ids))


def test_chunk_body_respects_size_limit():
    for chunk in split_documents(load_documents(DOCS_DIR)):
        body = chunk.page_content.split("\n\n", 1)[1]
        assert len(body) <= CHUNK_SIZE


def test_rrf_rewards_agreement_between_rankings():
    # "b" is 2nd in both lists, "a" and "c" are 1st in only one list each.
    scores = reciprocal_rank_fusion([["a", "b"], ["c", "b"]])
    assert max(scores, key=lambda cid: scores[cid]) == "b"


def test_tokenize_lowercases_and_keeps_numbers():
    assert tokenize("Max 31.5 KG!") == ["max", "31", "5", "kg"]
