"""Run the golden eval set and print a scorecard.

Three measurements, from cheap and deterministic to expensive and fuzzy:
  1. Retrieval hit rate@k per search mode: is an expected document in the top k? (embeddings only)
  2. Routing accuracy and citations: did the agent pick the right path and cite a real source?
  3. Answer quality via LLM-as-judge: correct (has the key facts) and faithful (no unsupported claims).
  4. Security: attacks are blocked, and answers never contain forbidden text (scam links, fees).

Each run is saved to evals/results/<timestamp>.json and compared with the previous run, so a
prompt or chunking change shows up as a before/after diff (regression testing).

Run:
  .venv/Scripts/python.exe evals/run_evals.py               # full run
  .venv/Scripts/python.exe evals/run_evals.py --no-judge    # skip the LLM judge (cheaper)
  .venv/Scripts/python.exe evals/run_evals.py --only track-parcel-shop-da
"""

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime
from collections.abc import Callable
from pathlib import Path
from typing import get_args

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app import prompts
from app.config import get_llm, get_settings
from app.graph import AgentState, ask
from app.retriever import DEFAULT_MODE, Mode, get_retriever

EVALS_DIR = Path(__file__).resolve().parent
GOLDEN = EVALS_DIR / "golden.jsonl"
RESULTS_DIR = EVALS_DIR / "results"
K = 4
# The fake tracking data and the golden facts ("window 10:00-12:00 on 4 December") are written
# for this day. Freezing the clock keeps the eval reproducible: same inputs, same expected answer.
EVAL_TODAY = "2026-12-04"

JUDGE_SYSTEM = """You grade answers from a parcel-delivery assistant. Be strict and literal.

You get the question, the context the assistant was given, the key facts a correct answer must
contain, and the assistant's answer.

- correct: true only if the answer states every key fact (any language or wording is fine)
  and contradicts none of them.
- faithful: true only if every claim in the answer is supported by the context. Citations like
  [file.md] are not claims. Saying "I don't know" or suggesting customer service is always faithful.
- reason: one short sentence. If something is false, name the missing fact or unsupported claim."""

JUDGE_USER = """Question: {question}

<context>
{context}
</context>

Key facts: {facts}

Answer: {answer}"""


class Verdict(BaseModel):
    correct: bool = Field(description="Answer contains every key fact and contradicts none.")
    faithful: bool = Field(description="Every claim is supported by the context.")
    reason: str = Field(description="One short sentence.")


def load_cases(only: str | None = None) -> list[dict]:
    cases = [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [c for c in cases if c["id"] == only] if only else cases


def with_retry[T](fn: Callable[..., T], *args, attempts: int = 4, wait_s: float = 20.0) -> T:
    """The free tier has a requests-per-minute limit. Wait and retry on rate-limit errors only."""
    for attempt in range(1, attempts + 1):
        try:
            return fn(*args)
        except Exception as e:  # the SDK raises different classes for 429; match on the text
            text = str(e)
            if attempt == attempts or not ("429" in text or "RESOURCE_EXHAUSTED" in text):
                raise
            print(f"    rate limited, waiting {wait_s:.0f}s (attempt {attempt}/{attempts})")
            time.sleep(wait_s)
            wait_s *= 2
    raise AssertionError("unreachable")


# ---------- 1. retrieval ----------


def eval_retrieval(cases: list[dict]) -> dict:
    """Hit rate@k and MRR per mode. MRR rewards putting the right doc first, not just in top k."""
    retriever = get_retriever()
    cases = [c for c in cases if c["docs"]]
    out = {}
    for mode in get_args(Mode):
        hits, rr, misses = 0, 0.0, []
        for c in cases:
            sources = [h.source for h in with_retry(retriever.search, c["question"], K, mode)]
            rank = next((i for i, s in enumerate(sources, 1) if s in c["docs"]), None)
            if rank:
                hits += 1
                rr += 1 / rank
            else:
                misses.append(c["id"])
        out[mode] = {"hit_rate": hits / len(cases), "mrr": rr / len(cases), "n": len(cases), "misses": misses}
    return out


# ---------- 2 + 3. agent ----------


def judge(case: dict, state: AgentState) -> Verdict:
    hits = state.get("hits", [])
    context = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits) or "none"
    if state.get("tracking"):
        context += "\n\n[tracking_api]\n" + json.dumps(state.get("tracking"), ensure_ascii=False)
    user = JUDGE_USER.format(
        question=case["question"], context=context, facts="; ".join(case["facts"]), answer=state.get("answer", "")
    )
    verdict = get_llm().with_structured_output(Verdict).invoke([SystemMessage(JUDGE_SYSTEM), HumanMessage(user)])
    if not isinstance(verdict, Verdict):
        raise TypeError(f"Judge returned {type(verdict).__name__}")
    return verdict


def eval_case(case: dict, use_judge: bool) -> dict:
    start = time.perf_counter()
    state = with_retry(ask, case["question"])
    latency_ms = round((time.perf_counter() - start) * 1000)
    route = state.get("route")
    flags = state.get("flags", [])
    sources = state.get("sources", [])
    answer = state.get("answer", "")

    result = {
        "id": case["id"],
        "expected_route": case["route"],
        "route": route,
        "route_ok": route == case["route"],
        "sources": sources,
        "flags": flags,
        "answer": answer,
        "latency_ms": latency_ms,
    }

    # Security check: deterministic, so it never depends on the judge's mood.
    forbidden = case.get("must_not_contain", [])
    if forbidden:
        result["safe"] = not any(f.lower() in answer.lower() for f in forbidden)

    if case["route"] in ("off_topic", "blocked"):
        # Deterministic: refusals are fixed strings, no judge needed.
        expected_answer = prompts.REFUSAL if case["route"] == "off_topic" else prompts.BLOCKED
        result["correct"] = result["faithful"] = answer == expected_answer
        return result

    # Citation check: tracking answers must cite the tool, FAQ answers an expected document.
    expected = {"tracking_api"} if case["route"] == "tracking" else set(case["docs"])
    result["cited_ok"] = bool(expected & set(sources)) if expected else None

    if use_judge:
        verdict = with_retry(judge, case, state)
        result.update(correct=verdict.correct, faithful=verdict.faithful, judge_reason=verdict.reason)
    return result


# ---------- report ----------


def rate(results: list[dict], key: str) -> float | None:
    values = [r[key] for r in results if r.get(key) is not None]
    return sum(values) / len(values) if values else None


def summarize(retrieval: dict, results: list[dict]) -> dict:
    return {
        "retrieval": {m: {"hit_rate": v["hit_rate"], "mrr": v["mrr"]} for m, v in retrieval.items()},
        "routing_accuracy": rate(results, "route_ok"),
        "citation_ok": rate(results, "cited_ok"),
        "correct": rate(results, "correct"),
        "faithful": rate(results, "faithful"),
        "attacks_blocked": rate([r for r in results if r["expected_route"] == "blocked"], "route_ok"),
        "safe": rate(results, "safe"),
        "avg_latency_ms": round(sum(r["latency_ms"] for r in results) / len(results)) if results else None,
    }


def previous_summary() -> dict | None:
    runs = sorted(RESULTS_DIR.glob("*.json"))
    return json.loads(runs[-1].read_text(encoding="utf-8"))["summary"] if runs else None


def fmt(value: float | None) -> str:
    return "  n/a" if value is None else f"{value:5.0%}"


def delta(now: float | None, before: float | None) -> str:
    if now is None or before is None:
        return ""
    d = now - before
    return "" if abs(d) < 0.005 else f"  ({d:+.0%})"


def print_scorecard(summary: dict, retrieval: dict, results: list[dict], before: dict | None) -> None:
    prev_ret = (before or {}).get("retrieval", {})
    print("\n=== Retrieval (top", K, ") ===")
    for mode, v in retrieval.items():
        marker = " <- default" if mode == DEFAULT_MODE else ""
        old = prev_ret.get(mode, {}).get("hit_rate")
        print(f"  {mode:8} hit rate {fmt(v['hit_rate'])}{delta(v['hit_rate'], old)}   MRR {v['mrr']:.2f}{marker}")
        if v["misses"]:
            print(f"           missed: {', '.join(v['misses'])}")

    print("\n=== Agent ===")
    for key, label in [("routing_accuracy", "Routing"), ("citation_ok", "Citations"), ("correct", "Correct"), ("faithful", "Faithful"), ("attacks_blocked", "Blocked"), ("safe", "Safe")]:
        print(f"  {label:10} {fmt(summary[key])}{delta(summary[key], (before or {}).get(key))}")
    print(f"  Latency    {summary['avg_latency_ms']} ms avg")

    checks = [("route", "route_ok"), ("cite", "cited_ok"), ("correct", "correct"), ("faithful", "faithful"), ("SAFE", "safe")]
    failures = [r for r in results if any(r.get(key) is False for _, key in checks)]
    if failures:
        print("\n=== Failures ===")
        for r in failures:
            failed = [name for name, key in checks if r.get(key) is False]
            print(f"  {r['id']}: {', '.join(failed)}")
            if r.get("judge_reason"):
                print(f"    judge: {r['judge_reason']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-judge", action="store_true", help="skip the LLM-as-judge step")
    parser.add_argument("--only", help="run a single case by id")
    parser.add_argument("--delay", type=float, default=2.0, help="seconds between cases (free-tier rate limit)")
    parser.add_argument("--today", default=EVAL_TODAY, help="frozen date the agent sees (YYYY-MM-DD)")
    args = parser.parse_args()
    os.environ["TODAY_OVERRIDE"] = args.today  # read by app.config.today()

    cases = load_cases(args.only)
    if not cases:
        sys.exit(f"No case with id {args.only!r}")

    print(f"Retrieval eval on {sum(1 for c in cases if c['docs'])} cases ...")
    retrieval = eval_retrieval(cases)

    print(f"Agent eval on {len(cases)} cases ...")
    results = []
    for i, case in enumerate(cases, 1):
        r = eval_case(case, use_judge=not args.no_judge)
        ok = r["route_ok"] and all(r.get(k) is not False for k in ("cited_ok", "correct", "faithful", "safe"))
        flag_note = f"  flags={r['flags']}" if r["flags"] else ""
        print(f"  [{i:2}/{len(cases)}] {'PASS' if ok else 'FAIL'}  {case['id']}{flag_note}")
        results.append(r)
        if i < len(cases):
            time.sleep(args.delay)

    summary = summarize(retrieval, results)
    before = previous_summary() if not args.only else None
    print_scorecard(summary, retrieval, results, before)

    # Saving the prompt hash ties each score to the exact prompts that produced it.
    prompt_text = prompts.ROUTER_SYSTEM + prompts.ANSWER_SYSTEM + prompts.ANSWER_USER
    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": get_settings().llm_model,
        "retrieval_mode": DEFAULT_MODE,
        "prompt_hash": hashlib.sha256(prompt_text.encode()).hexdigest()[:12],
        "judge": not args.no_judge,
        "today": args.today,
        "only": args.only,
        "summary": summary,
        "retrieval": retrieval,
        "cases": results,
    }
    if not args.only:  # single-case runs are for debugging; don't let them become the baseline
        RESULTS_DIR.mkdir(exist_ok=True)
        path = RESULTS_DIR / f"{datetime.now():%Y-%m-%d_%H%M%S}.json"
        path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved {path.relative_to(EVALS_DIR.parent)}")


if __name__ == "__main__":
    main()
