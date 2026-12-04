"""The agent as a LangGraph state machine.

START -> router --faq-------> retrieve -> generate -> END
                --tracking--> track -> retrieve -> generate -> END
                --off_topic-> refuse -> END

Router pattern, not ReAct: the LLM only classifies; code decides which tool runs. Every path
is predictable and testable, and the LLM cannot call a tool we did not intend.
"""

import json
import re
from dataclasses import asdict
from datetime import date
from functools import lru_cache
from typing import Literal, Required, TypedDict, cast

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from app.config import get_llm
from app.prompts import ANSWER_SYSTEM, ANSWER_USER, REFUSAL, ROUTER_SYSTEM
from app.retriever import get_retriever
from app.tools import extract_parcel_id, track_parcel

Route = Literal["faq", "tracking", "off_topic"]


class AgentUpdate(TypedDict, total=False):
    """What a node may return: a partial update. LangGraph merges it into the state.
    total=False makes every key optional, so {"route": "faq"} alone is a valid update."""

    route: Route
    parcel_id: str | None
    tracking: dict | None
    hits: list[dict]
    answer: str
    sources: list[str]


class AgentState(AgentUpdate):
    """The full state nodes read: every update key, plus the question the graph starts with.
    `question` is Required, so the type checker knows state["question"] is always safe."""

    question: Required[str]


class RouteDecision(BaseModel):
    """Structured output: the LLM must return this schema, so we never parse free text."""

    route: Route = Field(description="Where to send the message.")


# ---------- nodes ----------


def router_node(state: AgentState) -> AgentUpdate:
    decision = get_llm().with_structured_output(RouteDecision).invoke(
        [SystemMessage(ROUTER_SYSTEM), HumanMessage(state["question"])]
    )
    # The library is typed as returning "dict or any BaseModel". This check tells the type
    # checker it is our RouteDecision, and fails loudly at runtime if it ever is not.
    if not isinstance(decision, RouteDecision):
        raise TypeError(f"Router returned {type(decision).__name__}, expected RouteDecision")
    parcel_id = extract_parcel_id(state["question"])
    # Deterministic override: a valid tracking number in the message means tracking,
    # whatever the LLM thinks. Code beats model where code can decide reliably.
    route = "tracking" if parcel_id else decision.route
    return {"route": route, "parcel_id": parcel_id}


def track_node(state: AgentState) -> AgentUpdate:
    # Read into a local variable once: the type checker narrows `str | None` to `str` after
    # the check, which it cannot do for a dict lookup like state["parcel_id"].
    parcel_id = state.get("parcel_id")
    if not parcel_id:
        return {"tracking": {"ok": False, "error": "missing_id", "message": "Ask the customer for the 11-digit tracking number."}}
    return {"tracking": track_parcel(parcel_id)}


def retrieve_node(state: AgentState) -> AgentUpdate:
    # Also runs on the tracking path: the docs explain what a status means and what to do next.
    hits = get_retriever().search(state["question"], k=4)
    return {"hits": [asdict(h) for h in hits]}


def generate_node(state: AgentState) -> AgentUpdate:
    hits = state.get("hits", [])
    tracking_result = state.get("tracking")
    context = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits) or "none"
    tracking = json.dumps(tracking_result, ensure_ascii=False) if tracking_result else "none"
    reply = get_llm().invoke(
        [
            SystemMessage(ANSWER_SYSTEM),
            # The model has no clock. Without today's date it cannot apply rules like
            # "no update for 10 business days = lost".
            HumanMessage(
                ANSWER_USER.format(
                    today=date.today().isoformat(), context=context, tracking=tracking, question=state["question"]
                )
            ),
        ]
    )
    allowed = {h["source"] for h in hits} | ({"tracking_api"} if tracking_result else set())
    return {"answer": reply.text, "sources": cited_sources(reply.text, allowed)}


def refuse_node(state: AgentState) -> AgentUpdate:
    return {"answer": REFUSAL, "sources": []}


# ---------- helpers and edges ----------


def cited_sources(answer: str, allowed: set[str]) -> list[str]:
    """Sources the answer cites, in order, keeping only ones we actually gave the model.
    A citation to a file that was not in the context is a hallucination and is dropped."""
    # Handles both [a.md] and [a.md, tracking_api].
    cited = [s.strip() for group in re.findall(r"\[([^\]]+)\]", answer) for s in group.split(",")]
    return [s for s in dict.fromkeys(cited) if s in allowed]


def route_after_router(state: AgentState) -> str:
    # Fail safe: if the route is ever missing, refuse rather than crash or answer blindly.
    route = state.get("route", "off_topic")
    return {"faq": "retrieve", "tracking": "track", "off_topic": "refuse"}[route]


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("router", router_node)
    g.add_node("track", track_node)
    g.add_node("retrieve", retrieve_node)
    g.add_node("generate", generate_node)
    g.add_node("refuse", refuse_node)

    g.add_edge(START, "router")
    g.add_conditional_edges("router", route_after_router, ["retrieve", "track", "refuse"])
    g.add_edge("track", "retrieve")
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", END)
    g.add_edge("refuse", END)
    return g.compile()


@lru_cache
def get_graph():
    return build_graph()


# Module-level graph for LangGraph Studio (`langgraph dev`, see langgraph.json).
# Compiling is cheap: no LLM, embedding or index work happens until a node runs.
graph = get_graph()


def ask(question: str) -> AgentState:
    # invoke() is typed as a plain dict; we know it has the AgentState shape.
    return cast(AgentState, get_graph().invoke({"question": question}))
