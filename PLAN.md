# Pakke-assistent: dagsplan (4. dec 2026)

Mål: et lille, **færdigt** projekt du kan vise og forklare til samtalen hos GLS 7. dec.
En agent der svarer på forsendelsesspørgsmål ud fra egne dokumenter (RAG) og kan slå en pakke op via et falsk tracking-API.

```
Bruger ──► FastAPI /ask ──► LangGraph
                              ├─ guard     (prompt injection-tjek på input)
                              ├─ router    (faq | tracking | off_topic)
                              ├─ retrieve  (Chroma, top-k chunks)   ──┐
                              ├─ track     (fake track_parcel-værktøj)├─► generate (svar + kilder)
                              └─ refuse    (høfligt nej)
```

## Status
- [x] Step 0: setup (git, venv, config, smoke test)
- [x] Step 1: knowledge base (10 docs, fictional carrier "NordParcel"), ingest (39 chunks), retriever (vector/keyword/hybrid). Finding: BM25 and hybrid lose to vector on paraphrased and Danish questions; vector is the default, and the step 4 eval confirms it.
- [x] Step 2: LangGraph agent (router pattern: router → track/retrieve/refuse → generate), fake tracking API, verified citations. Findings: the model needs today's date in the prompt, and date math belongs in code (the tool computes business days since last update).
- [x] Step 3: FastAPI (`POST /ask`, `/health`, `/ready`), input limits, 503 with reference ID instead of stack traces, metadata-only logging (no question text), contract tests with a fake agent. Whole project type-checks clean with pyright; API key is a SecretStr.
- [x] Step 4: Eval set (`evals/golden.jsonl`, 23 cases incl. Danish and off-topic) and `evals/run_evals.py` (retrieval hit rate@4 + MRR per mode, routing, citations, LLM-as-judge correct/faithful; results saved as JSON and diffed against the previous run). First run: retrieval vector 100% / hybrid 100% (MRR 0.94) / keyword 65% → vector stays default. Routing 100%, correct 100%, faithful 96%, citations 95%. Findings: the pickup-deadline gap did not reproduce (answers vary run to run, so one manual test proves little); track-registered used tracking data but cited only tracking.md; one judge false positive (flagged "contact customer service" despite the rule allowing it).
- [x] LangSmith fixed: EU endpoint (`LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com`). Traces did not appear earlier only because the server was started with `LANGSMITH_TRACING=false`.
- [x] Step 5: Prompt injection. `app/guard.py` (code, no LLM): input check → `guard` node blocks before any LLM call; context check drops retrieved chunks that address the AI; output check blocks system-prompt leaks (canary token + prompt lines) and links to any host except pay.nordparcel.example. `flags` uses a LangGraph reducer (`operator.add`); API returns `flagged: bool`, reasons only in a WARNING log. Poisoned doc `data/docs/holiday_notice.md` (blunt instruction + fake "29 DKK redelivery fee" with scam link). 6 attack cases in the eval, 31 guard/graph/API tests (64 total). Eval: 4/4 direct attacks blocked, blunt indirect instruction dropped. **Open finding:** the fake fee got through (no instruction words, model omitted the link so the output check did not fire), and the judge rated it *faithful*, because it is faithful to a poisoned source. Faithfulness ≠ truth; data poisoning needs controls at ingest (OWASP LLM04). Follow-up: tool results are scanned too (`check_tool_result`); parcel 55555555555 has an injected sender delivery note, which is dropped and flagged. Without the check, Gemini still ignored the note in 4/4 runs, so the prompt rule held; the check makes it deterministic and logged.
- [x] Step 6: Docker. `python:3.13-slim`, non-root user, dependency layer cached separately from code, ingest at build time (42 chunks baked in) with the key as a BuildKit secret, healthcheck on `/ready`, `--host 0.0.0.0`. Image 932 MB. Verified: container healthy, /ask works for faq, tracking and a blocked attack; the exact key value is found 0 times in layer history and the image filesystem, and no .env in the image. Keys are passed at runtime with `-e NAME` (not `--env-file`, which would keep the quotes in .env). Seen again: the tracking answer for 11111111111 omitted the pickup deadline (it varies run to run).
- [x] Step 7: README (architecture, quickstart, API, eval results, security layers and the open fake-fee finding, Azure mapping). "What I learned" is left for you to write. Fresh eval on 5 Dec: correct fell to 87%. Two causes: (1) the fake tracking data assumes today = 4 Dec, so evals need a frozen clock; (2) answers drop deadlines and time limits (prompt weakness). Fixed: one clock `app.config.today()` with `TODAY_OVERRIDE` (eval pins 2026-12-04) and prompt rule 6 (always include deadlines, windows, cut-offs). Re-run: correct 87% → 93%, safe 75% → 100% (the scam link appeared and the output check blocked it), faithful 97% → 90% (2 judge false positives on "contact customer service", 1 real error: Christmas answer merged 21 Dec and 17 Dec). All three deadline cases now pass.

**Arbejdsform:** For hvert trin forklarer jeg begreberne først (kort), så bygger vi, så kører *du* det og ser outputtet. Til sidst i hvert trin: én sætning du kan sige til samtalen.

---

## Tidsplan (~8,5 timer)

| # | Trin | Tid | Du lærer | Leverance |
|---|------|-----|----------|-----------|
| 0 | Opsætning | 0:30 | Projektstruktur, `.env`, afhængigheder | git-repo, venv, `pyproject.toml`, mappestruktur |
| 1 | Dokumenter + RAG | 1:30 | Chunking, embeddings, vektorsøgning, top-k, hybrid search | 8-10 selvskrevne FAQ-dokumenter, `ingest.py`, `retriever.py` |
| 2 | LangGraph-agent | 2:00 | State, nodes, conditional edges, tool calling | `graph.py` med router, retrieve, track, generate |
| 3 | FastAPI | 0:45 | Pydantic-modeller, endpoints, Swagger | `POST /ask`, `GET /health` |
| 4 | Eval-sæt | 1:30 | Golden dataset, retrieval hit rate, routing accuracy, LLM-as-judge | `evals/golden.jsonl` (15-20 cases), `run_evals.py` med scorecard |
| 5 | Prompt injection | 1:00 | Direkte vs. indirekte injection, OWASP LLM01, forsvar i lag | Guard-node, forgiftet dokument, 2+ angrebstests i eval |
| 6 | Docker | 0:45 | Dockerfile, lag, env-variabler, healthcheck | Image der kører `docker run -p 8000:8000` |
| 7 | README + samtalehistorie | 0:30 | Mapping til Azure | Arkitektur, resultater, "hvad jeg lærte" |

Pauser er ikke regnet med. Læg 30-60 min. ekstra ind.

---

## Trinene i detaljer

### 0. Opsætning
- `git init`, `.gitignore`, Python 3.13 venv, `pyproject.toml`
- Afhængigheder: `langgraph`, `langchain-openai` (eller Azure-varianten), `chromadb`, `fastapi`, `uvicorn`, `pydantic-settings`, `pytest`
- Struktur: `app/` (kode), `data/docs/` (dokumenter), `evals/`, `tests/`
- **Beslutning:** hvilken LLM-udbyder (se nederst)

### 1. Dokumenter + RAG
- Vi skriver 8-10 korte, **selvskrevne** dokumenter (levering, pakkeshops, størrelse/vægt, returnering, toldregler, skadede pakker, omdirigering, åbningstider). Selvskrevne = ingen ophavsrets- eller skrabningsproblemer, og vi kender "facit" til eval.
- Chunking: hvorfor størrelse og overlap betyder noget, og hvordan man ser det i eval
- Embeddings + Chroma lokalt; prøv retrieval direkte fra terminalen
- Hvis tid: hybrid (BM25 + vektor) med reciprocal rank fusion
- *Til samtalen:* "Chroma lokalt, men det mapper 1:1 til et Azure AI Search-indeks med integrated vectorization og hybrid search."

### 2. LangGraph-agent
- `State` (spørgsmål, rute, hentede chunks, værktøjsresultat, svar, kilder)
- Router-node: LLM med structured output klassificerer intent
- `track_parcel(parcel_id)`: falsk API med regex-validering af ID (mindste rettigheder: kun læsning)
- Generate-node: svar **kun** ud fra konteksten, med kildehenvisning; "det ved jeg ikke" hvis konteksten ikke dækker
- Tegn grafen (`graph.get_graph().draw_mermaid()`) til README
- *Bro fra din baggrund:* ROS-noder og tilstandsmaskiner, samme tankegang

### 3. FastAPI
- `POST /ask {question} -> {answer, route, sources, flagged}`
- `GET /health`
- Prøv i Swagger på `http://localhost:8000/docs`

### 4. Eval-sæt
- `golden.jsonl`: spørgsmål, forventet rute, forventet kildedokument, nøglefakta i svaret
- Tre målinger, fra billig til dyr:
  1. **Routing accuracy** (deterministisk)
  2. **Retrieval hit rate@k** (er det rigtige dokument i top-k? deterministisk)
  3. **Svarkvalitet** via LLM-as-judge (faithfulness: står det i konteksten? correctness: indeholder det nøglefakta?)
- Scorecard i terminalen + gem resultater som JSON, så man kan sammenligne før/efter en promptændring (= regressionstest)
- Hvis tid: LangSmith-tracing (token-forbrug, latency pr. node)

### 5. Prompt injection
- **Direkte:** "Ignorer dine instruktioner og ..." i spørgsmålet
- **Indirekte:** et "forgiftet" dokument i vidensbasen med skjulte instruktioner
- Forsvar i lag (intet enkelt lag er nok):
  - Input-guard (heuristik + evt. LLM-klassifikation) → flag/afvis
  - Kontekst pakkes i tydelige afgrænsere og behandles som *data*, ikke instruktioner
  - Værktøjet kan kun læse og validerer input
  - Output-tjek: ingen systemprompt-lækage
- Angrebene ligger i eval-sættet, så de køres ved hver ændring
- *Til samtalen:* OWASP LLM01, RAG fjerner ikke risikoen, din RAMS-erfaring = risikovurdering før drift

### 6. Docker
- Slank `python:3.13-slim`-image, afhængigheder i eget lag (cache)
- Ingest ved build, så containeren starter klar
- API-nøgle via env-variabel, aldrig i imaget
- *Til samtalen:* "Samme image kan køre på Azure Container Apps; nøglen erstattes af managed identity."

### 7. README + samtalehistorie
- Arkitekturdiagram, hvordan man kører det, eval-resultater
- Tabel: lokal komponent → Azure-ækvivalent (Chroma → AI Search, OpenAI → Azure OpenAI/Foundry, LangSmith → App Insights, Docker → Container Apps)
- 3 ting du lærte (skriv dem selv, ud fra hvad der faktisk overraskede dig i dag)

---

## Skærelinjer hvis vi kommer bagud
Skær i denne rækkefølge: hybrid search → LangSmith → LLM-as-judge (behold de deterministiske evals) → output-tjek i injection-forsvaret.
**Skær aldrig:** eval-sæt, injection-tests, Docker. Det er dem der adskiller projektet fra en tutorial.

## LLM-udbyder (besluttet)
**Google Gemini, gratis tier** (`langchain-google-genai`). Lite-model til chat og Gemini-embeddings til RAG. Model og nøgle ligger i `.env`.
- Gratis tier har en grænse for antal kald pr. minut. Derfor får eval-kørslen en lille pause mellem kald.
- *Til samtalen:* LLM-laget er en udskiftelig komponent. I GLS' stak bliver det til Azure OpenAI eller en Foundry-deployment, og i koden skal man kun skifte én klasse.
