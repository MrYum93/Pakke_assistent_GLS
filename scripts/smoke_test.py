"""Check that keys and models work before building anything on top.

Run:  .venv/Scripts/python.exe scripts/smoke_test.py
"""

import os
import time

from app.config import get_embeddings, get_llm, get_settings

s = get_settings()
print(f"LLM model:       {s.llm_model}")
print(f"Embedding model: {s.embedding_model}")
print(f"LangSmith:       {'on' if os.getenv('LANGSMITH_TRACING', '').lower() == 'true' else 'off'}")

t = time.perf_counter()
reply = get_llm().invoke("Answer with one word: what is the opposite of 'sender'?")
print(f"\n[LLM]  {reply.text!r}  ({time.perf_counter() - t:.1f}s)")
print(f"       tokens: {reply.usage_metadata}")

t = time.perf_counter()
vec = get_embeddings().embed_query("When will my parcel be delivered?")
print(f"\n[EMB]  vector with {len(vec)} dimensions, first 3: {[round(x, 4) for x in vec[:3]]}  ({time.perf_counter() - t:.1f}s)")

print("\nEverything works.")
