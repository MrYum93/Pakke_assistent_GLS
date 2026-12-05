# syntax=docker/dockerfile:1
#
# Build (the key is mounted for the ingest step only and is not stored in any layer):
#   set -a; source .env; set +a
#   docker build --secret id=google_api_key,env=GOOGLE_API_KEY -t pakke-assistent .
#
# Run (keys come from the environment at runtime, never from the image):
#   docker run --rm -p 8000:8000 -e GOOGLE_API_KEY -e LLM_MODEL -e EMBEDDING_MODEL \
#     -e LANGSMITH_TRACING -e LANGSMITH_API_KEY -e LANGSMITH_ENDPOINT -e LANGSMITH_PROJECT pakke-assistent

FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    ANONYMIZED_TELEMETRY=False

WORKDIR /srv

# Least privilege: the app runs as a normal user, not root.
RUN useradd --create-home --uid 1000 app

# Layer 1: dependencies. Only pyproject.toml is copied, with an empty stub package, so this slow
# layer is reused from cache until the dependency list changes, not on every code edit.
# The stub is uninstalled again: the real code runs from /srv (PYTHONPATH), so config.ROOT is
# /srv and data/docs is found. An installed copy in site-packages would point ROOT elsewhere.
COPY pyproject.toml .
RUN mkdir app && touch app/__init__.py \
    && pip install . \
    && pip uninstall -y pakke-assistent \
    && rm -rf app build *.egg-info

# Layer 2: code and knowledge base (changes often, cheap to rebuild).
ENV PYTHONPATH=/srv
COPY app/ app/
COPY data/docs/ data/docs/
RUN chown -R app:app /srv

USER app

# Layer 3: build the vector index, so a container starts ready instead of embedding on every
# start. The key exists only as a file in /run/secrets during this one RUN step.
# The embedding model must match the one used at runtime (see EMBEDDING_MODEL in app/config.py).
ARG EMBEDDING_MODEL=models/gemini-embedding-001
RUN --mount=type=secret,id=google_api_key,uid=1000 \
    GOOGLE_API_KEY="$(cat /run/secrets/google_api_key)" EMBEDDING_MODEL="$EMBEDDING_MODEL" \
    LANGSMITH_TRACING=false python -m app.ingest

EXPOSE 8000

# /ready, not /health: it also checks that the index is loaded.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=4)"

# 0.0.0.0, not 127.0.0.1: inside a container, localhost is not reachable from outside.
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
