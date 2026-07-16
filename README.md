<div align="center">

# 📚 BookRAG

### Agentic, grounding-verified RAG over a multimodal finance corpus

**Ask questions about SEC filings, annual reports, economic papers and finance books — and watch the pipeline execute live, node by node, with citations and a strict anti-hallucination gate that refuses to guess.**

![status](https://img.shields.io/badge/status-working-brightgreen)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![orchestration](https://img.shields.io/badge/orchestration-LangGraph-teal)
![frontend](https://img.shields.io/badge/frontend-Next.js%2015-black)
![llm](https://img.shields.io/badge/LLM-Groq%20%7C%20Ollama-orange)
![tests](https://img.shields.io/badge/tests-pytest-success)

</div>

---

## Table of contents

1. [What is BookRAG?](#what-is-bookrag)
2. [Why it's different](#why-its-different)
3. [Architecture](#architecture)
4. [The agent graph](#the-agent-graph)
5. [Retrieval pipeline](#retrieval-pipeline)
6. [Tech stack](#tech-stack)
7. [Quickstart](#quickstart)
8. [Docker](#docker)
9. [Evaluation](#evaluation)
10. [Configuration](#configuration)
11. [Project structure](#project-structure)
12. [Data sources](#data-sources)
13. [Testing](#testing)
14. [Troubleshooting](#troubleshooting)
15. [Roadmap](#roadmap)

---

## What is BookRAG?

BookRAG is an end-to-end RAG system built around one uncompromising principle: **an answer that cannot be verified against a retrieved source is not shipped**. Every response is grounded in retrieved excerpts, fact-checked by a dedicated grounding gate, and cited. When the gate can't verify a claim, the system expands the query and retries — and if it still can't, it says so plainly instead of guessing.

The corpus is **genuinely multimodal in the way that matters for finance**: not just clean prose, but SEC filings dense with financial **tables**, glossy annual-report PDFs, scanned public-domain texts that need OCR, and quantitative-finance papers. All acquired automatically from free, legal, API-driven sources.

The frontend makes the normally-invisible RAG pipeline **visible**: ask a question and watch each stage — rewrite → retrieve → rerank → generate → verify → retry — light up in real time as an executing flowchart, with per-node timings and a clickable trace.

> **New to RAG?** Retrieval-Augmented Generation means: instead of asking a language model to answer from memory (which hallucinates), you first **retrieve** relevant passages from your own documents, then require the model to answer **using only those passages**. BookRAG layers hybrid retrieval, cross-encoder reranking, a grounding gate, and an automatic retry on top of that base.

---

## Why it's different

Most RAG demos are a single chain: embed → search → prompt → answer. BookRAG differs in five concrete ways.

**1. It is actually agentic, not a linear chain.** A compiled LangGraph `StateGraph` with conditional edges and a **cyclic retry loop**. The graph decides where to go: small talk skips retrieval entirely; an unverifiable answer routes *backwards* into query expansion and retrieves again with cumulative context.

**2. It refuses to hallucinate, and this is enforced structurally.** A dedicated `evaluate_grounding` node re-reads the generated answer against the retrieved excerpts as a strict fact-checker. It **fails closed** — a parse error or an ambiguous verdict counts as *ungrounded*, never as a pass.

**3. Financial tables survive ingestion.** A naïve chunker splits a balance sheet down the middle and destroys it. BookRAG extracts tables natively (PyMuPDF `find_tables()` for PDFs, `pandas.read_html` per-`<table>` for SEC HTML), serialises them to Markdown, keeps them **whole** when they fit, and when they must be split, **repeats the header row on every piece** so a column never loses its label. Numbers stay attached to their meaning.

**4. Retrieval is hybrid *and* reranked.** Dense (BGE) + sparse (BM25) → Reciprocal Rank Fusion → **cross-encoder reranker**. RRF alone is a rank-position heuristic that never reads the text; the cross-encoder actually scores each (query, passage) pair.

**5. It measures itself.** An eval harness (`eval/`) scores retrieval hit-rate, MRR, grounding-gate accuracy, and answer coverage against a golden set that deliberately includes **unanswerable questions the system must refuse**. A "zero hallucination" claim is worthless without a number attached, so there's a number attached.

---

## Architecture

```
                     ┌──────────────────── acquire.py ─────────────────────┐
  1. Acquisition     │  SEC EDGAR · World Bank · arXiv q-fin ·              │ ──▶ corpus/ + manifest.json
     (legal, API)    │  annualreports.com · Internet Archive                │     (dedup by URL + SHA-256)
                     └─────────────────────────────────────────────────────┘
                                             │
                     ┌──────────────────── ingest.py ──────────────────────┐
  2. Multimodal      │  parse   PDF text + native tables + OCR fallback     │ ──▶ chroma_db/  (dense)
     ingestion       │          HTML → per-<table> Markdown extraction      │     bm25.pkl    (sparse)
                     │  chunk   structure-aware, header-repeating tables    │
                     │  embed   BGE-small (query/passage asymmetry honoured)│
                     └─────────────────────────────────────────────────────┘
                                             │
                     ┌──────────────── pipeline.py (LangGraph) ────────────┐
  3. Agent graph     │  rewrite+route → retrieve → rerank → generate        │
                     │        ↑                                    ↓        │
                     │   expand_query ◀── ungrounded ── evaluate_grounding  │
                     └─────────────────────────────────────────────────────┘
                                             │
                     ┌──────────── server/app.py (FastAPI + SSE) ──────────┐
  4. Serving         │  token stream · node_start/node_end · sources        │
                     │  SQLite: chats, rolling summaries, user profile      │
                     └─────────────────────────────────────────────────────┘
                                             │
                     ┌────────────── webnext/ (Next.js 15) ────────────────┐
  5. Live UI         │  React Flow pipeline · streamed answer + citations   │
                     │  trace timeline with per-node durations              │
                     └─────────────────────────────────────────────────────┘
```

---

## The agent graph

```
                 ┌──────────────────────┐
     START ─────▶│  rewrite_and_route   │  router LLM: rewrite query + pick intent
                 └──────────┬───────────┘
                     general│rag
              ┌─────────────┴─────────────┐
              ▼                           ▼
     ┌────────────────┐          ┌────────────────┐
     │ general_answer │          │    retrieve    │◀────────────┐
     └───────┬────────┘          └───────┬────────┘             │
             │                           ▼                      │
             │                   ┌────────────────┐             │
             │                   │     rerank     │  cross-encoder
             │                   └───────┬────────┘             │
             │                           ▼                      │
             │                   ┌────────────────┐             │
             │                   │    generate    │             │
             │                   └───────┬────────┘             │
             │                           ▼                      │
             │                 ┌───────────────────┐            │
             │                 │ evaluate_grounding│            │
             │                 └─────────┬─────────┘            │
             │                  grounded │ ungrounded           │
             │                           │  (first attempt only)│
             │                           │     ┌────────────────┴───┐
             │                           │     │   expand_query     │
             │                           │     └────────────────────┘
             ▼                           ▼
        ┌──────────────────────────────────────┐
        │        build_final_answer            │  answer + sources + disclaimer
        └──────────────────┬───────────────────┘
                           ▼
                          END
```

| Node | Model role | What it does |
|---|---|---|
| `rewrite_and_route` | router | Rewrites the query for retrieval **and** classifies intent (`rag` vs `general`) in one JSON call |
| `retrieve` | — | Hybrid dense + sparse search, RRF-fused. On retry, reuses first-attempt docs as cumulative context |
| `rerank` | — | Cross-encoder scores the top RRF candidates and re-orders them |
| `generate` | heavy | Grounded answer, restricted to the retrieved excerpts |
| `evaluate_grounding` | heavy | Strict fact-checker. Returns `{is_grounded, reason}`. **Fails closed** |
| `expand_query` | router | Adds finance synonyms / related concepts, then loops back to `retrieve` (once) |
| `general_answer` | general | Small talk — never touches the corpus |
| `build_final_answer` | — | Packages answer + sources, appends a disclaimer if still ungrounded |

The retry is capped at one pass. A second failure produces an honest disclaimer rather than an infinite loop.

---

## Retrieval pipeline

```
  query
    │
    ├──▶ dense   BGE-small embedding ──▶ Chroma (cosine HNSW)  ──▶ top 15
    │              └─ query prefix: "Represent this sentence for searching…"
    │                 (BGE is asymmetric — passages are embedded WITHOUT it)
    │
    └──▶ sparse  BM25Okapi                                     ──▶ top 15
                                                                    │
                        Reciprocal Rank Fusion  score = Σ 1/(60 + rank)
                                                                    │
                                                              top 20 candidates
                                                                    │
                        Cross-encoder rerank  (BAAI/bge-reranker-base)
                                    scores each (query, passage) pair
                                                                    │
                                                               top 5 → LLM
```

**Metadata filtering** is available on every query — narrow retrieval to a source, ticker, or form type (`{"source": "sec_edgar", "ticker": "AAPL"}`) so "what did Apple say about supply-chain risk in its 10-K" searches only Apple's 10-K. `GET /api/corpus/facets` lists the filterable values available in your corpus.

**Caching**: query embeddings and full pipeline answers are cached on disk by content hash, keyed against a corpus fingerprint so re-ingesting invalidates stale answers automatically. A cache hit short-circuits the graph and emits a `cache_hit` event to the UI.

---

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| Orchestration | **LangGraph** | Real conditional edges + cycles. A chain can't express "retry with an expanded query" |
| Vector store | **ChromaDB** (cosine HNSW) | Zero-config, persistent, runs on a laptop |
| Embeddings | **BAAI/bge-small-en-v1.5** | 384-dim, strong quality/CPU-cost ratio; asymmetric query/passage handling |
| Sparse | **BM25Okapi** | Catches exact tickers, section numbers, and rare terms that dense vectors blur |
| Fusion | **Reciprocal Rank Fusion** (k=60) | Rank-based, so it needs no score calibration between dense and sparse |
| Reranking | **BAAI/bge-reranker-base** | Cross-encoder actually reads the passage; RRF only sees rank positions |
| LLM | **Groq** (free) / **Ollama** (local) | OpenAI-compatible; swap by env var |
| Parsing | **PyMuPDF**, **pdfplumber-free** table extraction, **BeautifulSoup** + **pandas** | Native table extraction, OCR fallback for scanned pages |
| API | **FastAPI** + **SSE** | Streams tokens and per-node pipeline events over one connection |
| Memory | **SQLite** (WAL) | Rolling per-chat summary + cross-chat user profile |
| Frontend | **Next.js 15** + **React Flow** | The pipeline visualisation is the product surface |

---

## Quickstart

**Prerequisites:** Python 3.10+, Node 18+, and a free [Groq API key](https://console.groq.com/keys) (or Ollama running locally — or neither, see mock mode below).

```bash
# 1. Install
./setup.sh                       # venv + pip install + npm install

# 2. Configure
cp .env.example .env
#    set GROQ_API_KEY=...        (or leave blank and set BOOKRAG_MOCK_LLM=1)
#    set CONTACT_EMAIL=you@example.com   (required by the SEC's fair-access policy)

# 3. Build a corpus  (~200 documents from free, legal APIs)
pip install -r requirements-acquire.txt
python3 acquire.py               # resumable — rerun any time to top up
python3 ingest.py                # parse → chunk → embed → index

# 4. Run
./run.sh                         # FastAPI :8000  +  Next.js :5200
```

Open **http://localhost:5200**.

**No API key? No corpus?** `BOOKRAG_MOCK_LLM=1 ./run.sh` runs the entire graph and UI against a deterministic fake model — no key, no network. Useful for frontend work and for CI.

**Try a smaller corpus first:** `python3 ingest.py --sample --limit 20`

---

## Docker

```bash
cp .env.example .env             # add GROQ_API_KEY, or set BOOKRAG_MOCK_LLM=1
docker compose up --build
```

Brings up the FastAPI backend (`:8000`) and the Next.js UI (`:5200`), with `chroma_db/` on a named volume so your index survives rebuilds. With `BOOKRAG_MOCK_LLM=1` the whole stack demos with no API key at all.

---

## Evaluation

A RAG system that claims to be grounded but never measures grounding is just a claim. `eval/` measures it.

```bash
python eval/run_eval.py                  # full run
python eval/run_eval.py --no-rerank      # A/B: reranker off
```

| Metric | What it answers |
|---|---|
| **Hit-rate@k** | Did the correct source make it into the top-k at all? (retrieval ceiling) |
| **MRR** | How high did it rank? (reranker quality) |
| **Grounding accuracy** | When the answer *was* unsupported, did the gate correctly catch it? |
| **Refusal rate** | On deliberately unanswerable questions, did it correctly decline? |
| **Answer coverage** | Does the answer contain the expected facts? |
| **Latency** | p50 / p95 end-to-end |

The golden set (`eval/golden.jsonl`) intentionally contains questions the corpus **cannot** answer. A system that answers them confidently is failing, and the eval scores it as failing. Results are written to `eval/results.json`.

---

## Configuration

Everything is env-driven — see [`.env.example`](.env.example) for the fully-commented list.

| Variable | Default | Notes |
|---|---|---|
| `GROQ_API_KEY` | — | Presence auto-selects the Groq provider |
| `BOOKRAG_MOCK_LLM` | `0` | `1` = keyless deterministic model (no network) |
| `BOOKRAG_MODEL_HEAVY` | `llama-3.3-70b-versatile` | Writes **and** fact-checks the answer — the highest-leverage model slot |
| `BOOKRAG_EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | |
| `BOOKRAG_RERANK` | `1` | Cross-encoder reranking. `0` = RRF order only |
| `BOOKRAG_RERANK_CANDIDATES` | `20` | How many RRF candidates the cross-encoder rescores |
| `BOOKRAG_N_FINAL` | `5` | Chunks passed to the LLM |
| `BOOKRAG_CACHE` | `1` | Disk cache for query embeddings + answers |
| `BOOKRAG_MAX_CHUNKS_PER_DOC` | `0` | `0` = no cap. A non-zero cap **warns** about what it drops |
| `BOOKRAG_OCR` | `auto` | OCR fallback for scanned pages: `auto` \| `on` \| `off` |
| `CONTACT_EMAIL` | — | **No default.** `sec_edgar` refuses to run without it |

> **On `CONTACT_EMAIL`:** the SEC's fair-access policy requires a real contact address in the `User-Agent`. Shipping a default would send one person's address on every user's behalf, so there isn't one — the SEC downloader fails loudly instead.

---

## Project structure

```
bookrag/
├── acquire.py              # corpus acquisition CLI (idempotent, resumable)
├── ingest.py               # parse → chunk → embed → index
├── pipeline.py             # the LangGraph agent graph
├── config.py               # env-driven config, provider auto-detection
├── app.py                  # standalone Streamlit UI (alternative to webnext)
├── downloaders/            # one module per source; shared rate-limit + manifest
│   ├── common.py           #   RateLimiter, Manifest (URL + SHA-256 dedup), atomic writes
│   ├── sec_edgar.py        #   10-K / 20-F  (official JSON API)
│   ├── worldbank.py        #   economic reports
│   ├── arxiv_qfin.py       #   quant-finance papers
│   ├── public_domain.py    #   Internet Archive (the scanned/OCR path)
│   ├── annual_reports.py   #   annualreports.com
│   └── open_books.py       #   seed-file only (rights-cleared books)
├── utils/
│   ├── parsing.py          # PDF text + native tables + OCR; HTML → per-table Markdown
│   ├── chunking.py         # structure-aware; tables repeat their header on split
│   ├── embeddings.py       # BGE query/passage asymmetry handled explicitly
│   ├── retrieval.py        # dense + BM25 + RRF, metadata filtering
│   ├── rerank.py           # cross-encoder, graceful fallback to RRF
│   ├── cache.py            # content-hash disk cache (embeddings + answers)
│   └── llm.py              # provider abstraction + MockChat
├── server/
│   ├── app.py              # FastAPI + SSE
│   ├── rag_service.py      # graph → SSE event stream
│   ├── store.py            # SQLite (WAL): chats, messages
│   └── memory.py           # rolling chat summary + cross-chat user profile
├── webnext/                # Next.js 15 UI (React Flow pipeline visualisation)
├── eval/                   # golden set + metrics harness
├── tests/                  # pytest
└── docs/                   # spec, technical documentation, deck
```

---

## Data sources

Every source is public-domain, open-licensed, or government data. Nothing is scraped from behind a paywall, and nothing copyrighted is redistributed.

| Source | Content | Format | Why it's in the corpus |
|---|---|---|---|
| **SEC EDGAR** | 10-K / 20-F annual filings | HTML | Dense financial-statement **tables** — the hardest and most valuable case |
| **World Bank** | Open economic reports | PDF | Charts, data tables, infographics |
| **arXiv q-fin** | Quant-finance / econ papers | PDF | Equations, plots, results tables |
| **Internet Archive** | Public-domain finance texts | PDF | **Scanned** image pages — exercises the OCR path |
| **annualreports.com** | Investor annual reports | PDF | Glossy multi-column layouts |
| **Open books** | Rights-cleared textbooks | PDF | Long-form prose (seed-file driven, opt-in) |

Full detail in [ACQUIRING.md](ACQUIRING.md).

---

## Testing

```bash
pytest tests/ -q
```

Covers the parts most likely to break silently: table-header repetition on chunk splits, BGE query-vs-passage embedding asymmetry, RRF fusion math, the reranker's fallback path when the model can't load, cache hit/miss and TTL expiry, metadata filtering, and a full graph traversal under the mock LLM.

CI (`.github/workflows/ci.yml`) runs lint + tests on Python 3.11 and 3.12 and builds the Docker images. It requires no secrets — mock mode makes the whole pipeline testable offline.

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `bm25.pkl not found` | You haven't ingested yet. Run `python3 ingest.py` |
| Empty / irrelevant answers | Corpus too small. `python3 acquire.py --list` to check tallies, then top up |
| `sec_edgar requires a contact address` | Set `CONTACT_EMAIL=you@example.com`. This is intentional, not a bug |
| Ollama path fails | Pull the models first: `ollama pull qwen2.5:7b` |
| Reranker slow on first query | It's downloading the cross-encoder (~120 MB), once. Or set `BOOKRAG_RERANK=0` |
| Everything is slow, no GPU | Expected — embeddings run on CPU. Groq handles the LLM side, which is the slow part anyway |

---

## Roadmap

- [x] Cross-encoder reranking
- [x] Metadata filtering (per-source / per-ticker retrieval)
- [x] Eval harness with a golden set including unanswerable questions
- [x] Embedding + answer caching
- [x] Real token streaming
- [x] Docker Compose
- [ ] Incremental ingest (currently the collection is rebuilt from scratch each run)
- [ ] Separate, stronger judge model for the grounding gate (it currently self-evaluates)
- [ ] Move BM25 off pickled in-memory indices — they don't survive a large corpus
- [ ] Table-aware retrieval: route numeric questions preferentially to table chunks

---

<div align="center">

**Built to be inspected.** The pipeline is visible, the grounding gate is strict, and the eval harness will tell you when it's wrong.

</div>
