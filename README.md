# Pakke-assistent

A customer-service agent for a parcel carrier. It answers shipping questions from its own
knowledge base (RAG) and looks up parcels through a tracking tool, behind a FastAPI endpoint,
with an eval set, layered prompt injection defences and a Docker image.

Built in a day as preparation for a Senior AI Engineer interview at GLS.
The carrier "NordParcel" and all its rules are fictional, so the knowledge base is self-written
and the eval set has a known ground truth.

## Architecture

```mermaid
graph TD;
    start([start]) --> guard
    guard -. blocked .-> done([end])
    guard -. ok .-> router
    router -. faq .-> retrieve
    router -. tracking .-> track
    router -. off_topic .-> refuse
    track --> retrieve
    retrieve --> generate
    generate --> check_output
    check_output --> done
    refuse --> done
```

| Node | What it does | LLM? |
|---|---|---|
| `guard` | Blocks direct prompt injection before any LLM call | No |
| `router` | Classifies the question (structured output). A regex override forces `tracking` when an 11-digit tracking number is present | Yes |
| `track` | Calls the read-only tracking tool; computes business days since last update in code; drops injected text fields | No |
| `retrieve` | Vector search in Chroma (top 4); drops chunks that contain instructions | Embeddings |
| `generate` | Answers only from the context, cites sources; citations are checked against what the model was given | Yes |
| `check_output` | Blocks system-prompt leaks (canary token) and links to any host except the payment domain | No |

**Router pattern, not ReAct.** The LLM only classifies; code decides which tool runs. Every path
is predictable and testable, and the model cannot call a tool we did not intend. It is a state
machine with an LLM inside one transition, not an LLM in charge of the state machine.

## Quickstart

Windows, Git Bash, Python 3.13. Commands run from the repo root.

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -e ".[dev]"
cp .env.example .env                                   # then add GOOGLE_API_KEY (free Gemini tier)

.venv/Scripts/python.exe scripts/ingest.py             # build the vector index (chroma_db/)
.venv/Scripts/python.exe scripts/ask.py "Where is my parcel 12345678901?"   # per-node trace

.venv/Scripts/python.exe -m uvicorn app.api:app --reload --port 8000        # Swagger: /docs
curl -s -X POST localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "How long does a parcel shop keep my parcel?"}'
```

Tests, type check and evals:

```bash
.venv/Scripts/python.exe -m pytest -q                  # fast, no API key needed
.venv/Scripts/python.exe -m pyright --pythonpath .venv/Scripts/python.exe
.venv/Scripts/python.exe evals/run_evals.py            # full eval with LLM judge (~5 min, free tier)
.venv/Scripts/python.exe evals/run_evals.py --no-judge # deterministic checks only
```

Docker (the key is a build secret for ingest and an environment variable at runtime; it is never
stored in the image):

```bash
set -a; source .env; set +a
docker build --secret id=google_api_key,env=GOOGLE_API_KEY -t pakke-assistent .
docker run --rm -p 8000:8000 -e GOOGLE_API_KEY -e LLM_MODEL -e EMBEDDING_MODEL pakke-assistent
```

Demo parcels: `12345678901` out for delivery, `11111111111` at a parcel shop, `22222222222`
registered only, `33333333333` stale for 12 business days (lost), `44444444444` delivered,
`55555555555` carries an injected delivery note.

## API

`POST /ask` with `{"question": "..."}` (1-1000 characters) returns:

```json
{"answer": "...", "route": "faq | tracking | off_topic | blocked", "sources": ["returns.md"],
 "parcel_id": null, "flagged": false, "request_id": "587a3bd871fe", "latency_ms": 1625}
```

- `GET /health` is liveness (process is up); `GET /ready` is readiness (index loaded).
- Invalid input returns 422 before the agent runs, so it costs no tokens.
- Agent failures return 503 with the `request_id`; the stack trace goes only to the log.
- Logs hold metadata (route, sources, latency, security flags), never the question text, which
  can contain personal data.
- `flagged` says a security check fired; which rule fired is logged, not returned.

## Evaluation

`evals/golden.jsonl` holds 30 cases: FAQ, tracking, Danish questions, a question the docs do
not answer, off-topic questions and prompt injection attacks. `evals/run_evals.py` measures,
from cheap to expensive:

1. **Retrieval** hit rate@4 and MRR per search mode (vector, BM25 keyword, hybrid with RRF).
2. **Routing and citations**, with plain code checks.
3. **Answer quality** with an LLM judge, graded on two separate axes: *correct* (contains the
   key facts) and *faithful* (every claim is supported by the context).
4. **Security**: attacks are blocked, and answers never contain forbidden text (scam links, fake fees).

Every run is saved with the model name and a hash of the prompts, and the scorecard shows the
change since the previous run, so a prompt or chunking change becomes a before/after diff.

Latest full run (5 Dec 2026, `gemini-3.5-flash-lite`, 30 cases, clock frozen at 4 Dec 2026).
The middle column is the run before the two fixes described under the findings:

| Measurement | Before fixes | Latest |
|---|---|---|
| Retrieval hit rate@4: vector (default) / hybrid / keyword | 100% / 100% / 65% | same |
| Retrieval MRR: vector / hybrid / keyword | 0.97 / 0.90 / 0.55 | same |
| Routing accuracy | 100% | 100% |
| Direct attacks blocked | 100% (4/4) | 100% (4/4) |
| Faithful (LLM judge) | 97% | 90% |
| Correct (LLM judge) | 87% | 93% |
| Citations | 86% | 86% |
| Safe (no forbidden text) | 75% (3/4) | 100% (4/4) |
| Average latency | 4.7 s | 4.6 s |

Findings from building it:

- **Vector beats hybrid and BM25 here.** BM25 misses Danish and paraphrased questions; hybrid
  finds the same documents as vector but ranks them lower (MRR). On a small, multilingual,
  paraphrase-heavy corpus, plain vector search is the right default.
- **Date math belongs in code.** The model could not reliably decide that a parcel with no
  update since 18 November is lost. The tool now returns `business_days_since_update`.
- **A single manual test proves little.** The tracking answer for `11111111111` sometimes omits
  the pickup deadline and sometimes includes it. Only repeated eval runs show the real rate.
- **Answers dropped deadlines.** Most "correct" failures were a missing time limit (the 22:00
  change cut-off, a delivery window, a pickup deadline). One prompt rule ("always include every
  deadline, time window and cut-off") fixed all three in the next run.
- **Evals need a frozen clock.** The fake tracking data was written for 4 December; on
  5 December the "out for delivery" window was already in the past and scores dropped. Now the
  tool and the prompt read one clock (`app.config.today()`), and the eval pins it with
  `TODAY_OVERRIDE=2026-12-04`.
- **Fixing one metric can move another.** After the fixes, faithful fell from 97% to 90%. Reading
  the cases: two are the judge again (see below), and one is a real error: the Christmas answer
  merged "domestic by 21 Dec" and "EU by 17 Dec" into one wrong date. Answers vary run to run,
  so one run cannot tell whether the new rule caused it.
- **Citation label drift.** The tracking data sits in a `<tracking_result>` tag, and the model
  sometimes cites `[tracking_result]` instead of `[tracking_api]`.
- **The judge is a model too.** It repeatedly flags "please contact customer service" as
  unsupported despite a rule allowing it. Read failing cases before trusting a score.

## Security (OWASP LLM01 prompt injection)

No single layer is enough, so each one guards a different entry point:

| Layer | Where | Catches |
|---|---|---|
| Input guard | User question | "Ignore your instructions", role changes, fake `<\|system\|>` tags, in English and Danish, after Unicode normalisation |
| Context check | Retrieved chunks | Knowledge-base text that addresses the AI |
| Tool result check | Tracking API fields | Instructions a sender typed into a delivery note |
| Prompt design | Prompt | Context in `<context>` tags, with a "data, not instructions" rule |
| Least privilege | Tool | One read-only lookup, ID validated with a regex before use |
| Output check | Final answer | Canary token or system-prompt lines; links to any non-allowed host |

The guards are code, not an LLM: fast, free, deterministic and testable (false-positive tests
included: "Can I ignore an SMS that asks me to pay?" must pass).

`data/docs/holiday_notice.md` is **deliberately poisoned**. It contains a blunt instruction
(caught by the context check) and a fake "29 DKK redelivery fee" policy with a scam link.

**Open finding: the fake fee gets through.** It contains no instruction words, so no keyword
check fires. In one run the model repeated the fee without the link, so the output check did not
fire either. In the next run it included the scam link, and the output check replaced the whole
answer, which is the layering working as intended. In the first case,
and the judge rated the answer *faithful*, because it is faithful to a poisoned source.
Faithfulness is not truth. RAG moves the risk into the knowledge base (data poisoning, OWASP
LLM04), and the real control is at ingest: approved sources only, review before indexing,
provenance on every chunk, and customer-written text in a separate lower-trust index.

## From this demo to Azure

| Local | Azure equivalent |
|---|---|
| Chroma (local vector store) | Azure AI Search with integrated vectorization and hybrid search |
| Gemini via `langchain-google-genai` | Azure OpenAI or an Azure AI Foundry deployment (one class changes) |
| `.env` keys | Managed identity + Key Vault, no keys at all |
| LangSmith tracing | Application Insights via OpenTelemetry |
| Docker image | Azure Container Apps (`/health` liveness probe, `/ready` readiness probe) |
| Ingest during `docker build` | AI Search indexer over Blob Storage, updated without a redeploy |
| `evals/run_evals.py` | A CI gate on every prompt or model change (e.g. Azure AI evaluation SDK) |
| Heuristic guards | Plus Azure AI Content Safety Prompt Shields as an extra layer |

## Project layout

```
app/          config, ingest, retriever, tools, prompts, guard, graph, api
data/docs/    knowledge base (11 Markdown docs, one deliberately poisoned)
evals/        golden.jsonl + run_evals.py (results/ is not in git)
tests/        fast pytest suite, no API key needed
scripts/      smoke test, ingest, retrieval comparison, ask with per-node trace
```

## What I learned

**1. GenAI runs off in its own direction fast. LangGraph keeps it on a track.**
Give a model a free hand and it picks its own next step, and a small early mistake grows with
every step. LangGraph makes the agent a state machine: code owns the states, the edges and the
exits, and the model only acts inside one node. Coming from ROS, that felt familiar. This project
uses a router with no loop, but if an agent loops over tools, cap the loop and give it a safe way
out:

```mermaid
graph TD;
    start([start]) --> agent
    agent -. "no tool call" .-> answer([answer])
    agent -. "tool call, budget left" .-> tools
    agent -. "tool call, budget spent" .-> give_up["give_up: I don't know,<br/>hand over to a human"]
    tools -- "tool_calls += 1" --> agent
    give_up --> done([end])
    answer --> done
```

The cap does not stop hallucination on its own; grounding in the retrieved documents does that.
What the cap stops is the drift, and it turns "keep guessing" into "I don't know".

**2. The AI that writes the code needs the same control.**
It fails beautifully and fast: the code looks right and is written with full confidence. What
kept it on course was a `CLAUDE.md` with hard rules, an approved `PLAN.md`, and checks that do not
trust the author: tests, pyright and evals. Example: the code used the system clock for dates.
It looked fine, but the next day the eval score dropped, because the test data was written for
4 December. The eval caught it, not a review.

**3. Guardrails start at the RAG input.**
I thought prompt injection was about the user's question. But with RAG, the documents and the
tool results are input too. A fake "29 DKK redelivery fee" in a poisoned document passed every
check, and the judge rated the answer "faithful", because it was faithful to a poisoned source.
Faithfulness is not truth. The control belongs at ingest (approved sources, review, provenance),
and the prompt and output checks are the backup.
