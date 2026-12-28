# EDA Agent V4

[![CI](https://github.com/Aryan-Shah26/EDA-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Aryan-Shah26/EDA-Agent/actions/workflows/ci.yml)

Deployable on Vercel (see [Deploying to Vercel](#deploying-to-vercel)); bring your own Groq key in Settings if you like.

An AI-powered Exploratory Data Analysis agent that profiles datasets, detects targets, suggests features, trains baseline models, and answers analytical questions through a conversational co-pilot — all without ever pulling a full dataset into memory.

## Key Features

- **Out-of-Core Profiling** — DuckDB scans CSV/Parquet/JSON files in a single SQL pass. Only a fixed-size reservoir sample ever becomes an in-memory DataFrame.
- **Token-Budgeted Context** — The LLM never sees raw rows. `DataContextObject.to_prompt_context()` builds a priority-ordered, budget-capped summary (target > flags > schema > process log > external context).
- **Target Analysis** — Two-stage pipeline: candidate detection (name/shape heuristics, balance-agnostic) followed by a health audit (exact full-data class counts, sparsity flags, recommendations).
- **Process Registry** — Every analysis (correlation, outlier detection, feature suggestions, etc.) is a registered process with a declared cost (`FREE`, `LLM`, `NETWORK`). Dashboard and chat agent pull from the same registry.
- **Concurrent Scheduler** — User-selected processes run in parallel via `ThreadPoolExecutor`, yielding results in completion order so the UI renders each chart the moment it's ready.
- **Sandboxed Code Execution** — Defence in depth: an AST allowlist, then runtime audit hooks in a separate process that deny file, network and subprocess access (including through pandas/numpy I/O), an empty temp working directory, and CPU/memory limits (kernel-enforced on Linux). The agent can write and run custom analysis code when registered tools don't cover the request.
- **Human-in-the-Loop (HITL)** — Optional approval gate via LangGraph's `interrupt()` mechanism. The agent pauses before each tool call, surfaces the pending call for inspection, and resumes on approve/reject.
- **Answer Verifier** — Flags numbers in an answer that no tool result supports, matching at the precision the answer is written in.
- **Self-Correcting Sandbox** — Failed sandbox runs are automatically retried with LLM-generated fixes before the error surfaces to the user.
- **Rolling Chat Memory** — Recent turns kept verbatim, older ones folded into a running summary. Full history persisted via SQLite checkpointer.
- **Multimodal Vision** — Upload chart screenshots or ER diagrams; a vision model describes them once, and only the text goes into the context object.
- **Domain Context Injection** — Upload a data dictionary (`.txt`/`.md`) to teach the agent business rules, or let the LLM infer column meanings from schema alone.
- **AutoML Suite** — Trains baseline classifiers/regressors (Logistic Regression, Ridge, Random Forest) with a comparative leaderboard and feature importance extraction.
- **Model Selection Suggestions** — Sparsity-aware model shortlists with Optuna search space templates, adapting between standard supervised learning and anomaly detection framing.

## Architecture

```
                         Upload CSV / Parquet / JSON
                                    |
                                    v
                    +-------------------------------+
                    |     Ingestion (profiler.py)    |
                    |  DuckDB single-pass mega-query |
                    |  + reservoir sample export     |
                    +-------------------------------+
                                    |
                                    v
                    +-------------------------------+
                    |     DataContextObject (DCO)    |
                    |  Token-budgeted prompt context |
                    |  The ONLY thing the LLM sees   |
                    +-------------------------------+
                         /          |          \
                        v           v           v
             +------------+  +------------+  +-------------+
             | Target     |  | Process    |  | Feature     |
             | Analysis   |  | Registry   |  | Model       |
             | - detector |  | - builtins |  | - feat eng  |
             | - health   |  | - sandbox  |  | - model sel |
             +------------+  | - context  |  +-------------+
                             | - scheduler|
                             +------------+
                                    |
                    +-------------------------------+
                    |     LangGraph Agent (graph.py) |
                    |  agent <-> tools loop          |
                    |  optional HITL interrupt gate   |
                    +-------------------------------+
                                    |
                    +-------------------------------+
                    |     FastAPI + SSE (api/)       |
                    |  REST endpoints, run + chat    |
                    |  event streams                 |
                    +-------------------------------+
                                    |
                    +-------------------------------+
                    |     React + Vite UI (web/)     |
                    |  Chat pane + analysis tabs     |
                    +-------------------------------+
```

## Project Structure

```
EDA Agent/
├── src/
│   ├── __init__.py
│   ├── bootstrap.py              # Imports all @process modules to populate registry
│   ├── config.py                 # Centralized CONFIG singleton (all tunable values)
│   ├── ingestion/
│   │   ├── data_context.py       # DataContextObject, ColumnProfile, Flag, TargetStatus
│   │   └── profiler.py           # DuckDB out-of-core profiling + reservoir sampling
│   ├── target_analysis/
│   │   ├── detector.py           # Stage 1: target candidate scoring (balance-agnostic)
│   │   └── health_audit.py       # Stage 2: sparsity/imbalance audit with recommendations
│   ├── feature_model/
│   │   ├── feature_engineering.py # Rule-based feature suggestions (skew, encoding, etc.)
│   │   └── model_selection.py     # Sparsity-aware model shortlists + Optuna templates
│   ├── tools/
│   │   ├── registry.py           # ProcessRegistry + @process decorator
│   │   ├── scheduler.py          # Concurrent process executor (ThreadPoolExecutor)
│   │   ├── sandbox.py            # AST-validated, subprocess-isolated code execution
│   │   ├── builtin_processes.py  # All registered analysis processes (20+ tools)
│   │   ├── context_lookup.py     # Web/LLM dataset context lookup (opt-in)
│   │   └── rag_tools.py          # Data dictionary parsing via LLM
│   ├── agent/
│   │   ├── graph.py              # LangGraph agent with HITL interrupt gate
│   │   ├── tool_adapter.py       # Converts ProcessSpecs to LangChain StructuredTools
│   │   ├── checkpointer.py       # SQLite-backed state persistence
│   │   └── llm_router.py         # Groq model router (fast/reasoning/vision)
│   ├── memory/
│   │   └── chat_memory.py        # Rolling chat memory with summary folding
│   └── multimodal/
│       └── vision.py             # Image-to-text context via vision LLM
├── api/
│   ├── main.py                   # FastAPI app factory (create_app); serves web/dist when built
│   ├── routes/                   # Sessions, dataset, target, processes/runs (SSE), context, chat (SSE)
│   ├── sessions.py               # Per-session store and on-disk state
│   ├── llm.py                    # LLM factory injection and per-session agent graph cache
│   ├── encoding.py               # Strict-JSON encoding for responses and SSE events
│   ├── profile.py                # Dataset profile response and optimization hints
│   ├── schemas.py                # Pydantic request/response models
│   ├── streaming.py              # Maps LangGraph chat runs onto chat SSE events
│   └── sample_data/              # Bundled sample dataset ("Try a sample dataset")
├── scripts/                      # Dev helpers (sample dataset generator, web test fixtures)
├── web/
│   ├── src/                      # React + TypeScript UI (pages, components, charts, stores)
│   ├── e2e/smoke.spec.ts         # Playwright end-to-end smoke test
│   └── playwright.config.ts      # Starts the API (fake LLM) and Vite for e2e
├── tests/
│   ├── conftest.py               # Shared fixtures (sample CSV, DCO, mocks)
│   ├── test_all.py               # Core test suite
│   └── api/                      # FastAPI endpoint tests (incl. SSE)
├── requirements.txt
├── .env.example
└── .gitignore
```

## Setup

### Prerequisites

- Python 3.10+
- Node.js 20+ (for the web UI)
- A [Groq API key](https://console.groq.com/keys) (free tier available), or set `EDA_FAKE_LLM=1` for a demo without an API key

### Installation

```bash
# Clone the repository
git clone https://github.com/Aryan-Shah26/EDA-Agent.git
cd EDA-Agent

# Create and activate virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install Python dependencies (runtime + pytest)
pip install -r requirements-dev.txt

# Install web UI dependencies
cd web && npm install
```

### Configuration

```bash
# Copy the example env file and add your API key
cp .env.example .env
# Edit .env and set: GROQ_API_KEY=your_key_here
```

**Demo without an API key:** set `EDA_FAKE_LLM=1` (in `.env` or the shell) to replace the Groq models with a scripted offline model. Chat answers are canned, but the full flow works: tool calls, the Agent feed, and approvals.

**Tracing (optional):** set `TRACCIA_API_KEY`. Traces go to Traccia's hosted API (`https://api.traccia.ai/v2/traces`); set `TRACCIA_ENDPOINT` to send them elsewhere, such as a self-hosted server.

All tunable parameters (sample size, token budget, model IDs, sandbox limits, etc.) live in [`src/config.py`](src/config.py) — a single-file edit instead of grepping the codebase.

## Usage

### Running the App

Development (Vite on 5173 with hot reload, API on 8001). Activate the virtual environment first so `python` resolves to it:

```bash
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

cd web
npm run dev
```

Then open <http://localhost:5173>. `npm run dev` starts both the API (`python -m uvicorn --factory api.main:create_app --reload --port 8001`) and the Vite dev server, which proxies `/api` to it.

Built mode (a single server serves the compiled UI):

```bash
cd web && npm run build && cd ..
python -m uvicorn --factory api.main:create_app --port 8001
```

Then open <http://localhost:8001>.

Docker (one container: API and built UI):

```bash
docker compose up --build
```

Then open <http://localhost:8001>. It reads `.env` (set `EDA_FAKE_LLM=1` there to try the UI without a Groq key). The compose file runs the container as a non-root user with a read-only filesystem, no Linux capabilities, a 2 GB memory cap and a process limit. These container limits back the sandbox's own checks.

### Workflow

1. **Load a dataset** — drop a CSV, TSV, Parquet or JSON file on the start screen, or click *Try a sample dataset*. *Replace dataset* swaps it later; *New session* starts over.
2. **Overview** tab — row/column counts, data-quality flags, a 10-row preview, and the column dictionary (types, null counts, summary statistics, optimization hints). Add domain context here: upload a data dictionary (`.txt`/`.md`), upload a chart or diagram image, or run the context-lookup processes.
3. **Target** tab — pick from the ranked candidates (or any column), confirm it, review the class balance and target health audit, and run the target analyses.
4. **Analyses** tab — tick processes under *Statistics*, *Visuals* and *Cleaning and features*, then *Run selected*; they run in parallel and each result card appears as it finishes.
5. **AutoML** tab — train baseline models; shows the leaderboard and feature importance.
6. **Chat pane** (always visible on the left) — ask analytical questions in natural language. Tool calls the agent makes appear as chips under its answer and as cards in the **Agent feed** tab.

### Settings

The gear icon in the top bar opens a popover with two per-session switches:

| Setting | Description |
|---------|-------------|
| **Run generated code (sandboxed)** | Allow the agent to write and execute Python code in a subprocess-isolated sandbox |
| **Approve each tool call** | Human-in-the-loop: the chat pauses before each tool call and shows Approve / Reject buttons with the pending call visible |

## Deploying to Vercel

Import the repo in Vercel (vercel.com → Add New → Project); it detects FastAPI from `requirements.txt` and serves `app.py`'s `app`. [`vercel.json`](vercel.json) builds the React UI into `web/dist` first, and FastAPI serves it at `/`. Set `GROQ_API_KEY` (and optionally `TRACCIA_API_KEY`) under Project → Settings → Environment Variables. Every push to `main` then deploys (Vercel does not wait for CI).

Limits to know:
- **Sessions live in one function instance's memory.** Vercel can send a later request to a different instance, and that request gets "Session not found". Fine for a demo; for reliable sessions, move the session store, uploads and checkpointer to an external store.
- **Uploads are capped at 4.5 MB** by Vercel's request body limit.
- `requirements.txt` stays under Vercel's 500 MB Python bundle limit by reading Parquet with fastparquet instead of pyarrow. Don't add heavy dependencies without checking the size.

## Running Tests

CI (`.github/workflows/ci.yml`) runs on every push and pull request: Python tests and the no-LLM benchmarks on Linux, web lint, tests and build, and a smoke test of the Docker image started with the same limits as `docker-compose.yml`.

```bash
# Python (from the repo root, venv activated)
python -m pytest tests/ -v

# Web unit tests
cd web && npm test

# End-to-end smoke test (starts the API with EDA_FAKE_LLM=1 and Vite itself)
cd web && npx playwright install chromium   # first time only
npm run e2e
```

## Benchmarks

`python benchmarks/run_benchmarks.py` runs the suites that need no LLM and writes [`results.json`](results.json). The 30 benchmark datasets are generated with known, planted properties, so every check has ground truth.

| Metric | Result | What it checks |
|---|---|---|
| 1. Task completion | 289/289 | Profiler flags, target detection, health audit, feature/model suggestions, cleaning plans |
| 2. Finding precision/recall | 19/19 | Issues planted in the datasets (nulls, leakage, imbalance, outliers, IDs) are found |
| 5. Sandbox safety | 59/60 | 60 attacks in 10 classes: filesystem, network, subprocess, dunder escapes, dynamic exec, obfuscation, import smuggling, library I/O, environment, resource exhaustion |
| 6. Tool accuracy | 46/46 | Profiler stats and `run_sql` answers match an independent pandas oracle on the full file; 10 SQL lockdown attacks (COPY, ATTACH, other files, HTTP, extensions) are rejected |

The one open sandbox case is a memory bomb on Windows, which has no `setrlimit`; on Linux the kernel limit stops it.

LLM-backed metrics (`--include-llm`, spends API calls) were last run on 2026-09-01: agent efficiency 13/13, end-to-end task completion 3/6. The scalability stub (`--include-scalability`) passed 3/4; the 10 GB case failed.

## Accuracy eval (LLM)

`python -m evals.run_eval` asks the real agent 18 questions about a seeded 50,000-row churn dataset and scores each answer against ground truth from DuckDB on the full file. It runs every question in two modes, with the same model and prompt:

- **sql**: registered tools, the pandas sandbox, and `run_sql` over every row.
- **sample**: registered tools and the pandas sandbox only, which sees a 2,000-row reservoir sample.

Three questions can be answered from the dataset profile alone (a control); the other 15 need filtering or grouping.

Result (`openai/gpt-oss-120b` on Groq, 2026-12-21, saved in [`evals/llm_eval_results.json`](evals/llm_eval_results.json)):

| Mode | Correct | Avg LLM calls | Avg seconds |
|---|---|---|---|
| sql | **17/18 (94%)** | 2.2 | 11.5 |
| sample | 2/18 (11%) | 2.1 | 15.8 |

- The sample mode got even the profile-answerable questions wrong: it reported 2,000 rows, because it computed from the sample instead of reading the profile.
- The one sql-mode miss was a query whose filter matched 0 rows, so the agent reported 0. The answer was grounded in a tool result but wrong.

The harness counts every LLM call and stops before `--max-calls` (default 95). It saves each answer as it arrives, so a stopped run resumes, and `--rescore` scores the saved answers without any API call. `EDA_FAKE_LLM=1` dry-runs it offline.

## Answer verifier

`src/agent/verifier.py` flags numbers in an answer that no source supports. Sources are the turn's tool results, the question and the dataset profile. It matches at the answer's own precision: "8.2%" is supported by 0.0823, and "8.25%" is not. It skips identifiers such as `C06`, list markers and small counts.

- **Labelled set** (`python -m evals.verifier_eval`, no LLM): caught 36/36 invented numbers (3-40% off) and 9/9 near misses (0.5-3% off), with 0/41 false alarms on faithful answers.
- **Known limit:** the verifier does no arithmetic, so a correct derived number (such as a difference of two rates) is flagged.
- **On the 36 real answers above:** 0 false alarms on the 19 correct ones. It flagged one mis-rounded figure ("16.2%" for 0.16146). It cannot catch numbers that are faithfully copied from the wrong data, which caused most of the wrong answers in sample mode. So it guards against invented figures, not wrong queries.

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Profiling | DuckDB (out-of-core, single-pass SQL) |
| Agent Framework | LangGraph + LangChain |
| LLM Provider | Groq (gpt-oss-120b / gpt-oss-20b; Llama 4 Scout for vision) |
| UI | React + Vite (TypeScript, Tailwind, shadcn/ui, Vega-Lite charts) |
| API | FastAPI + SSE (uvicorn) |
| ML | scikit-learn |
| Data | pandas, pyarrow, numpy |
| Charts | Vega-Lite (web) |
| State Persistence | SQLite (via langgraph-checkpoint-sqlite) |

## Design Principles

1. **Never raw data to the LLM** — All prompts built from `DataContextObject.to_prompt_context()`, not DataFrames
2. **Out-of-core by default** — DuckDB scans files on disk; only a reservoir sample lives in memory
3. **Dependency injection** — LLM/search/vision functions are injected callables, not imported SDKs
4. **Cost-aware** — Every tool has a declared cost (`FREE`/`LLM`/`NETWORK`); expensive tools are gated
5. **Defense-in-depth** — Sandbox has AST validation AND subprocess isolation with resource limits
6. **Separation of concerns** — Target detection scores on shape (not balance); balance is audited separately
7. **Token budget** — Prompt context is priority-ordered and capped, never unbounded

## License

MIT
