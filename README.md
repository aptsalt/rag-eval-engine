<p align="center">
  <h1 align="center">RAG Eval Engine</h1>
  <p align="center">
    Retrieval-Augmented Generation with a built-in evaluation harness
  </p>
</p>

<p align="center">
  <a href="#features"><strong>Features</strong></a> &middot;
  <a href="#quick-start"><strong>Quick Start</strong></a> &middot;
  <a href="#architecture"><strong>Architecture</strong></a> &middot;
  <a href="#mcp-server"><strong>MCP</strong></a> &middot;
  <a href="#api-reference"><strong>API</strong></a> &middot;
  <a href="#retrieval-benchmark"><strong>Benchmark</strong></a> &middot;
  <a href="#configuration"><strong>Config</strong></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.12+-blue?logo=python&logoColor=white" alt="Python 3.12+" />
  <img src="https://img.shields.io/badge/Next.js-16-black?logo=next.js&logoColor=white" alt="Next.js 16" />
  <img src="https://img.shields.io/badge/FastAPI-0.168+-009688?logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Qdrant-Vector_DB-dc382c?logo=qdrant&logoColor=white" alt="Qdrant" />
  <img src="https://img.shields.io/badge/Ollama-LLM-000000?logo=ollama&logoColor=white" alt="Ollama" />
  <img src="https://img.shields.io/badge/TypeScript-strict-3178c6?logo=typescript&logoColor=white" alt="TypeScript" />
  <a href="https://github.com/aptsalt/rag-eval-engine/actions/workflows/ci.yml"><img src="https://github.com/aptsalt/rag-eval-engine/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <img src="https://img.shields.io/badge/license-MIT-green" alt="License" />
</p>

---

## What is this?

RAG Eval Engine is a RAG system that doesn't just answer questions — it can also **score how well it answers them**. Queries (streamed or not) and batch test-set runs are judged by an LLM for faithfulness and relevance (and more in batch mode), stored in SQLite and charted in the dashboard.

**The problem:** Most RAG systems are black boxes. You stuff documents in, get answers out, and hope they're good.

**The solution:** Build evaluation into the pipeline itself.

**Measured:** on BEIR SciFact (300 test queries), hybrid retrieval reaches 0.687 NDCG@10 against 0.645 for vector search alone and 0.654 for BM25. CI re-runs [this benchmark](#retrieval-benchmark) on every push.

> Streamed queries (`"stream": true`, the dashboard's default mode) are scored, logged and cached after the stream finishes. Their scores appear on the Eval page, not in the chat.
>
> **The API is open unless you set `RAG_API_KEY`.** See [API access](#api-access).

---

## Features

### Hybrid Retrieval
- **Vector search** via Qdrant (cosine similarity)
- **Sparse search** via BM25 keyword matching
- **Weighted Reciprocal Rank Fusion** (k=60) merges both rankings; `alpha` sets the vector/BM25 weight
- Tune the balance between semantic understanding and keyword precision

### Document Ingestion
- Supports **PDF, DOCX, TXT, Markdown**, and 15+ code file types
- **3 chunking strategies**: fixed-size, recursive (default), semantic (sentence-boundary aware)
- Configurable chunk size and overlap with token-aware sizing
- Batch embedding with progress tracking

### Semantic Query Cache (FACT Pattern)
- **Embedding-based** similarity matching on Qdrant `_query_cache` collection
- Configurable threshold (default 0.95) and TTL (default 1 hour)
- Cache hit tracking with latency savings dashboard
- A hit skips retrieval, generation and judging

### Multi-Provider LLM Routing
- **Ollama-first** (qwen2.5-coder, llama3, mistral, deepseek, etc.)
- **OpenAI** (`gpt-*`, `o1*`, `o3*`) when `RAG_OPENAI_API_KEY` is set
- **Anthropic** (`claude-*`) via httpx when `RAG_ANTHROPIC_API_KEY` is set
- Automatic routing: `claude-*` → Anthropic, `gpt-*` → OpenAI, else → Ollama
- **Per-query cost estimate** from a static price table (approximate: see Known limitations)
- **Streaming SSE** for all three providers
- The dashboard model picker lists local Ollama models; cloud models are selected through the API
- Context window management with token budgeting

### MCP Server
- Expose RAG as **MCP tools** for Claude Code / any MCP client
- Tools: `rag_query`, `rag_retrieve`, `rag_ingest_text`, `rag_collections`, `rag_metrics`
- JSON-RPC 2.0 over stdio (standard MCP transport)
- Example registration in `mcp-config.json`

### Adaptive Retrieval
- **Auto-tune** (opt in with `"auto_tune": true`) picks alpha and top-k from historical eval scores
- Correlates retrieval parameters with faithfulness + relevance
- Bins alpha values and selects optimal configuration per collection
- Minimum 10 queries before tuning activates

### Evaluation (the differentiator)
| Metric | What it measures | Method |
|---|---|---|
| **Faithfulness** | Is the answer grounded in retrieved context? | LLM-as-judge |
| **Relevance** | Does the answer address the question? | LLM-as-judge |
| **Hallucination Rate** | What fraction of claims are ungrounded? | LLM-as-judge |
| **Context Precision** | Are retrieved chunks actually relevant? | Heuristic |
| **Context Recall** | Did we retrieve all necessary info? | LLM-as-judge (needs ground truth) |

- Four metrics use an LLM judge (the same model that generated the answer); context precision is word overlap
- **Lightweight mode** (default for queries) computes faithfulness and relevance only. The other metrics are stored as empty, and the dashboard shows them as "Not measured"
- Batch eval on test sets computes the full set and bypasses the query cache, so every question is answered and judged again
- **Heuristic fallbacks** (word overlap) for faithfulness, relevance and hallucination when the judge call fails
- All results stored in SQLite with timestamps for time-series analysis
- **Auto-generate** test questions from your documents

### Dashboard (6 pages)
| Page | Purpose |
|---|---|
| **Query Playground** | Chat interface with streaming, model selector, eval score badges, source citations, cache hit & cost badges |
| **Document Management** | Drag-and-drop upload, chunking strategy picker, file type badges, collection stats, toast notifications |
| **Retrieval Explorer** | Test hybrid retrieval independently, tune alpha/top-k, auto-tune recommendations, expand/collapse chunks |
| **Evaluation Dashboard** | Time-series charts, cache stats, cost tracking, CSV export, collection filter, auto-refresh |
| **Test Sets** | Create/manage test Q&A sets, auto-generate questions, run batch evaluations |
| **Settings** | System status, available models, full configuration display |

- **Dark mode** with system preference detection and manual toggle
- **Responsive** — works on mobile with collapsible sidebar
- **Real-time streaming** — watch tokens appear as the LLM generates
- **Skeleton loading** shimmer states replace all loading spinners
- **Toast notifications** for success/error feedback
- **CSV export** for evaluation metrics
- **Keyboard shortcuts** — `Ctrl+K` to focus query; `K`, `D`, `R`, `E` to switch pages
- **Cache hit badges** and cost tracking on query responses

### Screenshots

| Query Playground | Document Management |
|---|---|
| ![Query Playground](screenshots/01-query-playground.png) | ![Documents](screenshots/02-documents.png) |

| Retrieval Explorer | Evaluation Dashboard |
|---|---|
| ![Retrieval](screenshots/03-retrieval.png) | ![Evaluation](screenshots/04-eval.png) |

| Test Sets | Settings |
|---|---|
| ![Test Sets](screenshots/05-test-sets.png) | ![Settings](screenshots/06-settings.png) |

The evaluation screenshot uses 12 made-up example rows to show the layout; its scores are not results. Measured results are in [Retrieval benchmark](#retrieval-benchmark).

---

## MCP Server

RAG Eval Engine can be used as an MCP server, letting Claude Code (or any MCP client) query your knowledge base directly.

### Setup

Add to your `.claude/settings.json` or project `.mcp.json`:

```json
{
  "mcpServers": {
    "rag-eval-engine": {
      "command": "/path/to/rag-eval-engine/.venv/bin/python",
      "args": ["-m", "src.mcp_server"],
      "cwd": "/path/to/rag-eval-engine"
    }
  }
}
```

Use the virtual environment's Python from [Quick Start](#quick-start), and keep Qdrant running. `pip install -e .` also installs the server as the `rag-mcp` command.

### Available Tools

| Tool | Description |
|---|---|
| `rag_query` | Full RAG pipeline — retrieve, generate, optionally evaluate |
| `rag_retrieve` | Hybrid search returning ranked chunks with scores |
| `rag_ingest_text` | Ingest raw text into a collection |
| `rag_collections` | List collections with doc/chunk/vector counts |
| `rag_metrics` | Get evaluation metrics summary |

---

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                   Next.js Dashboard                  │
│  Query | Documents | Retrieval | Eval | Test Sets    │
└──────────────────────┬──────────────────────────────┘
                       │ REST API + SSE
┌──────────────────────▼──────────────────────────────┐
│                  FastAPI Gateway                      │
│  /ingest  /query  /retrieve  /evaluate  /metrics     │
└───┬──────────┬──────────┬──────────┬────────────────┘
    │          │          │          │
┌───▼───┐ ┌───▼───┐ ┌───▼────┐ ┌───▼─────┐
│Ingest │ │Hybrid │ │Generate│ │Evaluate │
│Pipeline│ │Ranker │ │Engine  │ │Engine   │
└───┬───┘ └───┬───┘ └───┬────┘ └───┬─────┘
    │    ┌────┴────┐    │          │
    ▼    ▼         ▼    ▼          ▼
┌────────┐┌──────┐┌──────┐┌──────┐┌────────┐
│Qdrant  ││Vector││BM25  ││Ollama││SQLite  │
│VectorDB││Search││Index ││/LLM  ││Metrics │
└────────┘└──────┘└──────┘└──────┘└────────┘
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| **API** | FastAPI 0.168+, Pydantic 2, Python 3.12+ (CI: 3.12 and 3.14) |
| **Embeddings** | sentence-transformers 6 (local), OpenAI (optional) |
| **Vector DB** | Qdrant (client 1.21+) |
| **Sparse Search** | BM25 via rank-bm25 |
| **LLM** | Ollama (primary), OpenAI SDK 3, Anthropic over httpx |
| **Documents** | PyMuPDF 2 (PDF; AGPL or commercial licence), python-docx, plain text |
| **Database** | SQLite (WAL mode) for metrics and cache stats |
| **Dashboard** | Next.js 16, React 19, Tailwind CSS 4, Recharts 3, TypeScript 6.0 |
| **Checks** | Ruff, Pyright strict, pytest, ESLint 9 |
| **Containers** | Docker Compose (Qdrant + API + Dashboard) |

---

## Quick Start

### Prerequisites

- Python 3.12+
- Node.js 22.12+ (`.nvmrc` pins 26)
- [Ollama](https://ollama.com) running locally
- [Qdrant](https://qdrant.tech) running locally (or via Docker)

### 1. Start infrastructure

```bash
# Start Qdrant
docker run -d -p 6333:6333 -v qdrant_data:/qdrant/storage qdrant/qdrant

# Pull an LLM model
ollama pull qwen2.5-coder:14b
```

### 2. Start the API

```bash
python -m venv .venv && source .venv/bin/activate
cp .env.example .env  # edit as needed
pip install -e ".[dev]"
uvicorn src.main:app --reload --port 8000
```

### 3. Start the dashboard

```bash
cd dashboard
npm ci
npm run dev
```

Open **http://localhost:3000**

### Docker Compose (full stack)

```bash
docker compose up -d
```

This starts Qdrant, the API, and the dashboard with health checks and resource limits. Ollama must be running on the host. Compose forwards `RAG_API_KEY`, `RAG_OPENAI_API_KEY` and `RAG_ANTHROPIC_API_KEY` from your environment or `.env` to the API container.

---

## API Reference

### API access

Without `RAG_API_KEY` the API has no authentication: anyone who can reach it can read, ingest and delete. Set it to require `Authorization: Bearer <key>` or `X-API-Key: <key>` on every route except `/health`. In the dashboard, enter the same key on the Settings page. The MCP server runs in-process and does not use it.

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | System health check |
| `GET` | `/api/settings` | Current configuration (includes cache settings) |
| `GET` | `/api/models` | List available Ollama models |
| `POST` | `/api/ingest` | Upload and ingest files |
| `GET` | `/api/ingest/{job_id}` | Check ingestion job status |
| `GET` | `/api/collections` | List document collections |
| `DELETE` | `/api/collections/{name}` | Delete a collection |
| `POST` | `/api/retrieve` | Retrieve ranked chunks (hybrid search) |
| `POST` | `/api/query` | Full RAG pipeline (retrieve + generate + eval) |
| `GET` | `/api/metrics` | Aggregate eval metrics with time-series |
| `GET` | `/api/metrics/{query_id}` | Per-query eval breakdown |
| `GET` | `/api/cache/stats` | Cache hit rate, entries, latency savings |
| `DELETE` | `/api/cache` | Clear the semantic query cache |
| `GET` | `/api/retrieval/optimal-params` | Auto-tuned alpha and top-k recommendation |
| `POST` | `/api/test-sets` | Create a test Q&A set |
| `GET` | `/api/test-sets` | List test sets |
| `GET` | `/api/test-sets/{id}` | Get one test set |
| `DELETE` | `/api/test-sets/{id}` | Delete a test set |
| `POST` | `/api/test-sets/auto-generate` | Auto-generate test questions from documents |
| `POST` | `/api/evaluate/batch` | Run batch evaluation on a test set |
| `GET` | `/api/evaluate/runs` | List evaluation runs |

---

## Configuration

All settings are configurable via environment variables (prefix `RAG_`) or `.env` file:

```bash
# Infrastructure
RAG_QDRANT_URL=http://localhost:6333
RAG_OLLAMA_URL=http://localhost:11434

# Embeddings
RAG_EMBEDDING_MODEL=all-MiniLM-L6-v2      # or BAAI/bge-base-en-v1.5, text-embedding-3-small

# Chunking
RAG_CHUNKING_STRATEGY=recursive            # or fixed, semantic
RAG_CHUNK_SIZE=512                         # tokens per chunk
RAG_CHUNK_OVERLAP=50                       # overlap between chunks

# LLM
RAG_DEFAULT_MODEL=qwen2.5-coder:14b       # default LLM model

# Retrieval
RAG_HYBRID_ALPHA=0.7                       # 0=pure BM25, 1=pure vector
RAG_DEFAULT_TOP_K=5                        # chunks to retrieve

# Evaluation
RAG_EVAL_ON_QUERY=true                     # false turns scoring off for every /api/query request
RAG_EVAL_LIGHTWEIGHT=true                  # only faithfulness+relevance per query

# Cache
RAG_CACHE_ENABLED=true                     # enable semantic query cache
RAG_CACHE_THRESHOLD=0.95                   # similarity threshold for cache hits
RAG_CACHE_TTL_SECONDS=3600                 # cache entry time-to-live

# Cloud LLM (optional)
RAG_OPENAI_API_KEY=sk-...                  # enables gpt-* / o1* / o3*
RAG_ANTHROPIC_API_KEY=sk-ant-...           # enables claude-*
```

---

## Project Structure

```
rag-eval-engine/
├── src/
│   ├── main.py                    # FastAPI entry point + middleware
│   ├── config.py                  # Pydantic settings
│   ├── mcp_server.py              # MCP server (JSON-RPC over stdio)
│   ├── caching/
│   │   └── query_cache.py         # Semantic query cache (FACT pattern)
│   ├── ingestion/
│   │   ├── loader.py              # PDF, DOCX, text, code loading
│   │   ├── chunker.py             # 3 chunking strategies
│   │   └── embedder.py            # Local + OpenAI embeddings → Qdrant
│   ├── retrieval/
│   │   ├── vector_search.py       # Qdrant semantic search
│   │   ├── sparse_search.py       # BM25 keyword search
│   │   ├── hybrid_ranker.py       # Reciprocal Rank Fusion
│   │   └── auto_tune.py           # Adaptive retrieval param optimization
│   ├── generation/
│   │   ├── prompt_builder.py      # RAG prompt construction
│   │   ├── llm_client.py          # Ollama + OpenAI + Anthropic, streaming
│   │   └── cost_tracker.py        # Token-based cost calculation
│   ├── evaluation/
│   │   ├── metrics.py             # Faithfulness, relevance, hallucination scoring
│   │   ├── eval_pipeline.py       # Query pipeline + batch eval + cache
│   │   └── test_sets.py           # Test dataset management + auto-generation
│   ├── routes/
│   │   ├── ingest.py              # /api/ingest, /api/collections
│   │   ├── retrieve.py            # /api/retrieve
│   │   ├── query.py               # /api/query (+ SSE streaming)
│   │   └── evaluate.py            # /api/evaluate, /api/metrics, /api/test-sets
│   └── db/
│       └── models.py              # SQLite schema + migrations
├── dashboard/                     # Next.js App Router
│   └── src/
│       ├── app/
│       │   ├── page.tsx           # Query Playground (streaming + eval + cache)
│       │   ├── documents/         # Document upload & management
│       │   ├── retrieval/         # Retrieval Explorer + auto-tune
│       │   ├── eval/              # Evaluation dashboard + cost + cache stats
│       │   ├── test-sets/         # Test set management & batch eval
│       │   └── settings/          # Configuration & status
│       ├── components/
│       │   ├── sidebar.tsx        # Navigation + keyboard shortcuts
│       │   ├── toast.tsx          # Toast notification system
│       │   └── skeleton.tsx       # Shimmer skeleton loading components
│       └── lib/
│           ├── api.ts             # Type-safe API client
│           └── utils.ts           # Formatting utilities
├── tests/                         # 95 pytest cases
├── eval_datasets/                 # Sample Q&A pairs
├── sample_docs/                   # Sample PDFs for testing
├── mcp-config.json                # MCP server registration config
├── .github/workflows/ci.yml       # CI pipeline (lint, type check, test, build)
├── docker-compose.yml             # Full stack with health checks
├── Dockerfile                     # Python API container
└── pyproject.toml                 # Project metadata & deps
```

---

## Retrieval benchmark

The LLM-judge scores above need a model server. Retrieval is measured separately, without one, on [BEIR SciFact](https://huggingface.co/datasets/BeIR/scifact) (5,183 abstracts, 300 test queries), using the engine's own BM25 index, vector search, `all-MiniLM-L6-v2` embedder and rank fusion.

```bash
pip install -e ".[dev,eval]"
python -m benchmarks.scifact --check   # CPU only; CI runs this on every push
```

| Ranking (test queries) | NDCG@10 | Recall@10 | MRR@10 |
|---|---|---|---|
| BM25 | 0.654 | 0.786 | 0.618 |
| Vector | 0.645 | 0.783 | 0.605 |
| Hybrid, default `alpha=0.7` | 0.669 | 0.806 | 0.630 |
| Hybrid, `alpha=0.5` chosen on train | **0.687** | **0.838** | **0.644** |

`alpha` was picked from seven values by NDCG@10 on 807 train queries (two train queries that also appear in test were dropped first). On test, `alpha=0.5` gains 0.042 NDCG@10 over vector search alone (95% paired bootstrap interval 0.018 to 0.066) and 0.018 over the default (0.004 to 0.032). The default is still 0.7: this is one dataset of scientific claims, so tune on your own documents before changing it.

Not covered: chunking (each abstract is indexed whole), generation, and the LLM judge. Full output is in [`benchmarks/results/scifact.json`](benchmarks/results/scifact.json).

---

## Testing

```bash
pip install -e ".[dev]"
ruff check src/ tests/
pyright src/
pytest tests/ -v

cd dashboard && npm run lint && npm run typecheck && npm run build
```

**Tests** (`pytest`):
- Chunking strategies (fixed, recursive, semantic) — 24
- BM25 indexing and Reciprocal Rank Fusion — 15
- Eval score parsing and heuristics — 21
- API endpoints — 8
- API key, pricing and streamed-query recording — 20
- Retrieval metrics and benchmark split handling — 4
- Unmeasured scores, and batch runs with cached questions — 3

They use fake models and an in-memory Qdrant; no LLM or embedding model is called. The dashboard has no tests.

---

## Known limitations

- Streamed answers carry no usage data, so their token counts and cost are estimated.
- A stream that fails or is abandoned midway is not recorded.
- The cost estimate comes from a static price table, and judge calls are not counted.
- A judge reply with no number in it is scored 0.5, and so is context recall when its judge call fails.
- Rows scored in lightweight mode before December 2026 hold 0, not empty, for hallucination rate and context precision.
- `use_reranker` is reported by `/api/settings` but has no effect.
- Authentication is a single shared key; there are no users or roles.

---

## Key Design Decisions

1. **Ollama-first**: Designed for local LLMs. No API keys needed to get started. Cloud providers are optional.
2. **Hybrid retrieval**: Pure vector search misses keyword matches. Pure BM25 misses semantic meaning. RRF gives you both.
3. **Eval built-in**: Not a separate tool or pipeline. Non-streaming queries can be scored in-line.
4. **Semantic caching**: An embedding-based cache catches semantically similar queries, not just exact matches.
5. **Adaptive retrieval**: Retrieval parameters are correlated with eval scores to suggest alpha/top-k.
6. **SQLite for metrics**: Zero-config, WAL mode for concurrent access. Metrics are a write-heavy append-only workload — perfect for SQLite.
7. **Heuristic fallbacks**: When a judge call fails, word-overlap heuristics provide approximate scores.
8. **MCP integration**: Expose your knowledge base as tools for AI coding assistants via the Model Context Protocol.

---

## License

The code in this repository is MIT ([LICENSE](LICENSE)). PDF ingestion depends on [PyMuPDF](https://pymupdf.readthedocs.io/en/latest/about.html#license-and-copyright), which is licensed under the **AGPL-3.0** or a commercial licence from Artifex. If you distribute this project, or offer it to others over a network, the AGPL terms apply to that use unless you buy the commercial licence or replace the PDF parser (`src/ingestion/loader.py`).
