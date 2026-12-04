"""Compare vector, keyword and hybrid search side by side.

Run with the built-in example questions:
    .venv\\Scripts\\python.exe scripts\\try_retrieval.py
Or with your own question:
    .venv\\Scripts\\python.exe scripts\\try_retrieval.py "Can I send a laptop?"
"""

import sys

from app.retriever import get_retriever

EXAMPLES = [
    "How heavy can a parcel be?",  # plain question
    "Can I send fireworks to my brother?",  # exact keyword in the doc
    "I got a text asking me to pay a redelivery fee, is that real?",  # meaning, few shared words
    "Hvor længe ligger min pakke i pakkeshoppen?",  # Danish question, English docs
]


def show(question: str, k: int = 3) -> None:
    retriever = get_retriever()
    print(f"\n=== {question}")
    for mode in ("vector", "keyword", "hybrid"):
        hits = retriever.search(question, k=k, mode=mode)
        print(f"  {mode}:")
        if not hits:
            print("    (no hits)")
        for h in hits:
            print(f"    {h.score:>8}  {h.source} > {h.section}")


if __name__ == "__main__":
    for q in sys.argv[1:] or EXAMPLES:
        show(q)
