"""Tjekker at nøgler og modeller virker, før vi bygger noget ovenpå.

Kør:  .venv\\Scripts\\python.exe scripts\\smoke_test.py
"""

import os
import time

from app.config import get_embeddings, get_llm, get_settings

s = get_settings()
print(f"LLM-model:       {s.llm_model}")
print(f"Embedding-model: {s.embedding_model}")
print(f"LangSmith:       {'til' if os.getenv('LANGSMITH_TRACING', '').lower() == 'true' else 'fra'}")

t = time.perf_counter()
reply = get_llm().invoke("Svar med ét ord på dansk: hvad er det modsatte af 'afsender'?")
print(f"\n[LLM]  {reply.text!r}  ({time.perf_counter() - t:.1f}s)")
print(f"       tokens: {reply.usage_metadata}")

t = time.perf_counter()
vec = get_embeddings().embed_query("Hvornår bliver min pakke leveret?")
print(f"\n[EMB]  vektor med {len(vec)} dimensioner, første 3: {[round(x, 4) for x in vec[:3]]}  ({time.perf_counter() - t:.1f}s)")

print("\nAlt virker.")
