"""Retrieval: find the chunks most relevant to a question.

Three modes, so you can compare them:
- vector:  embedding similarity. Matches meaning, works across languages and synonyms.
- keyword: BM25. Matches exact words. Strong on numbers, codes and rare terms.
- hybrid:  both, merged with Reciprocal Rank Fusion (RRF). Same idea as hybrid search in
           Azure AI Search.
"""

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from langchain_chroma import Chroma
from rank_bm25 import BM25Okapi

from app.config import get_embeddings, get_settings
from app.ingest import COLLECTION

Mode = Literal["vector", "keyword", "hybrid"]

# Vector is the default: our questions are paraphrased ("heavy" vs "weight") and can be in
# Danish, where BM25 finds nothing. Hybrid pays off when queries contain exact codes (parcel
# IDs, product numbers). The eval in step 4 measures hit rate per mode to confirm the choice.
DEFAULT_MODE: Mode = "vector"


@dataclass
class Hit:
    chunk_id: str
    source: str
    section: str
    text: str
    score: float  # meaning depends on mode: cosine similarity, BM25 score or RRF score


# Filler words that carry no topic. Without this, BM25 ranked "Personal data" first for
# "Can I send fireworks to my brother?" because of words like "to", "my" and "can".
STOPWORDS = set(
    "a an and are as at be by can could do does for from get got has have how i if in into is it "
    "its me my of on or our so that the their them then there these this to was we what when where "
    "which who why will with would you your".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"\w+", text.lower()) if t not in STOPWORDS]


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Merge ranked lists. Each list gives 1 / (k + rank) to each id.

    Uses rank, not raw score, because cosine similarity and BM25 scores are on different
    scales and cannot be added directly. k=60 is the value from the original RRF paper; it
    stops the number-one hit of a single list from dominating.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return scores


class Retriever:
    def __init__(self) -> None:
        chroma_dir = get_settings().chroma_dir
        if not chroma_dir.exists():
            raise RuntimeError("No index found. Run: .venv/Scripts/python.exe scripts/ingest.py")
        self.store = Chroma(
            collection_name=COLLECTION, embedding_function=get_embeddings(), persist_directory=str(chroma_dir)
        )
        # BM25 is built in memory from the same chunks, so Chroma stays the single source of truth.
        data = self.store.get(include=["documents", "metadatas"])
        self.chunks = {cid: (text, meta) for cid, text, meta in zip(data["ids"], data["documents"], data["metadatas"])}
        self.bm25_ids = data["ids"]
        self.bm25 = BM25Okapi([tokenize(t) for t in data["documents"]])

    def _hit(self, chunk_id: str, score: float) -> Hit:
        text, meta = self.chunks[chunk_id]
        return Hit(chunk_id, meta["source"], meta["section"], text, round(score, 4))

    def vector_search(self, query: str, k: int) -> list[tuple[str, float]]:
        results = self.store.similarity_search_with_score(query, k=k)
        # Cosine distance -> similarity. Every chunk is stored with an id, so doc.id is never None here.
        return [(doc.id, 1.0 - distance) for doc, distance in results if doc.id is not None]

    def keyword_search(self, query: str, k: int) -> list[tuple[str, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(zip(self.bm25_ids, scores), key=lambda x: x[1], reverse=True)
        return [(cid, float(s)) for cid, s in ranked[:k] if s > 0]

    def search(self, query: str, k: int = 4, mode: Mode = DEFAULT_MODE) -> list[Hit]:
        if mode == "vector":
            return [self._hit(cid, s) for cid, s in self.vector_search(query, k)]
        if mode == "keyword":
            return [self._hit(cid, s) for cid, s in self.keyword_search(query, k)]

        # Hybrid: take a wider candidate pool from each, then fuse and cut to k.
        pool = k * 3
        fused = reciprocal_rank_fusion(
            [[cid for cid, _ in self.vector_search(query, pool)], [cid for cid, _ in self.keyword_search(query, pool)]]
        )
        best = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:k]
        return [self._hit(cid, s) for cid, s in best]


@lru_cache
def get_retriever() -> Retriever:
    """One shared instance: loading the index and building BM25 happens once per process."""
    return Retriever()
