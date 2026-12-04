"""HTTP API: makes the agent available to other systems.

Run:  .venv/Scripts/python.exe -m uvicorn app.api:app --reload --port 8000
Docs: http://127.0.0.1:8000/docs  (Swagger UI, generated from the Pydantic models)
"""

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.graph import FinalRoute, ask
from app.retriever import get_retriever

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("pakke_assistent")


# ---------- contract ----------


class AskRequest(BaseModel):
    # Length limits are a cheap first defence: they cap token cost per request and block
    # huge payloads before anything reaches the LLM.
    question: str = Field(min_length=1, max_length=1000, examples=["Where is my parcel 12345678901?"])


class AskResponse(BaseModel):
    answer: str
    route: FinalRoute
    sources: list[str] = Field(description="Documents (or tracking_api) the answer cites.")
    parcel_id: str | None = None
    flagged: bool = Field(
        default=False, description="A security check fired. Reasons are logged server side, not returned."
    )
    request_id: str = Field(description="Quote this when reporting a problem; it is in the server log.")
    latency_ms: int


# ---------- app ----------


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the index and build BM25 once at startup instead of on the first request.
    # If the index is missing, startup fails: a broken container never looks healthy.
    log.info("retriever ready: %d chunks", len(get_retriever().chunks))
    yield


app = FastAPI(
    title="Pakke-assistent",
    version="0.1.0",
    description="RAG + LangGraph agent that answers parcel and shipping questions.",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    """Liveness: the process is running. Cheap, no dependencies."""
    return {"status": "ok"}


@app.get("/ready")
def ready() -> dict:
    """Readiness: the service can answer (index loaded)."""
    try:
        chunks = len(get_retriever().chunks)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    return {"status": "ready", "chunks": chunks}


@app.post("/ask", response_model=AskResponse)
def ask_endpoint(req: AskRequest) -> AskResponse:
    request_id = uuid.uuid4().hex[:12]
    start = time.perf_counter()
    try:
        result = ask(req.question)
    except Exception:
        # Full stack trace to the log, only a reference to the client.
        log.exception("request_id=%s agent failed", request_id)
        raise HTTPException(
            status_code=503, detail=f"The assistant is temporarily unavailable. Reference: {request_id}"
        )

    latency_ms = int((time.perf_counter() - start) * 1000)
    route = result.get("route", "off_topic")
    sources = result.get("sources", [])
    flags = result.get("flags", [])
    # Log metadata only, never the question text: it can contain names, addresses or phone
    # numbers (GDPR). The request_id links a log line to a support case.
    log.info("request_id=%s route=%s sources=%s latency_ms=%d", request_id, route, sources, latency_ms)
    if flags:
        # Security events at WARNING so they can be alerted on. The reasons stay server side:
        # telling an attacker which rule fired helps them rephrase around it.
        log.warning("request_id=%s security_flags=%s", request_id, flags)

    return AskResponse(
        answer=result.get("answer", ""),
        route=route,
        sources=sources,
        parcel_id=result.get("parcel_id"),
        flagged=bool(flags),
        request_id=request_id,
        latency_ms=latency_ms,
    )
