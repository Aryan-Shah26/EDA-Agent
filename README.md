# EDA Agent V4

An AI-powered Exploratory Data Analysis agent that profiles datasets, detects targets, suggests features, trains baseline models, and answers analytical questions through a conversational co-pilot — all without ever pulling a full dataset into memory.

## Key Features

- **Out-of-Core Profiling** — DuckDB scans CSV/Parquet/JSON files in a single SQL pass. Only a fixed-size reservoir sample ever becomes an in-memory DataFrame.
- **Token-Budgeted Context** — The LLM never sees raw rows. `DataContextObject.to_prompt_context()` builds a priority-ordered, budget-capped summary (target > flags > schema > process log > external context).
- **Target Analysis** — Two-stage pipeline: candidate detection (name/shape heuristics, balance-agnostic) followed by a health audit (exact full-data class counts, sparsity flags, recommendations).
- **Process Registry** — Every analysis (correlation, outlier detection, feature suggestions, etc.) is a registered process with a declared cost (`FREE`, `LLM`, `NETWORK`). Dashboard and chat agent pull from the same registry.
- **Concurrent Scheduler** — User-selected processes run in parallel via `ThreadPoolExecutor`, yielding results in completion order so the UI renders each chart the moment it's ready.
- **Sandboxed Code Execution** — AST-validated, subprocess-isolated Python execution with kernel-enforced resource limits. The agent can write and run custom analysis code when registered tools don't cover the request.
- **Human-in-the-Loop (HITL)** — Optional approval gate via LangGraph's `interrupt()` mechanism. The agent pauses before each tool call, surfaces the pending call for inspection, and resumes on approve/reject.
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
│   ├── streaming.py              # SSE event helpers
│   └── sample_data/              # Bundled sample dataset ("Try a sample dataset")
├── web/
│   ├── src/                      # React + TypeScript UI (pages, components, charts, stores)
│   ├── e2e/smoke.spec.ts         # Playwright end-to-end smoke test
│   └── playwright.config.ts      # Starts the API (fake LLM) and Vite for e2e
├── ui/
│   ├── app.py                    # Streamlit entry point + sidebar settings
│   ├── state.py                  # Centralized session state defaults
│   ├── dashboard.py              # Upload, profile, target, category checklists, AutoML
│   ├── chat.py                   # AI Co-Pilot tab (LangGraph + HITL UI)
│   └── render.py                 # Result renderers (tables, charts, heatmaps, boxplots)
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

# Install Python dependencies
pip install -r requirements.txt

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

All tunable parameters (sample size, token budget, model IDs, sandbox limits, etc.) live in [`src/config.py`](src/config.py) — a single-file edit instead of grepping the codebase.

## Usage

### Running the App

Development (Vite on 5173 with hot reload, API on 8000). Activate the virtual environment first so `python` resolves to it:

```bash
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

cd web
npm run dev
```

Then open <http://localhost:5173>. `npm run dev` starts both the API (`python -m uvicorn --factory api.main:create_app --reload --port 8000`) and the Vite dev server, which proxies `/api` to it.

Built mode (a single server serves the compiled UI):

```bash
cd web && npm run build && cd ..
python -m uvicorn --factory api.main:create_app --port 8000
```

Then open <http://localhost:8000>.

### Workflow

1. **Upload** a CSV or Parquet file via the sidebar
2. **Data Profile** tab shows schema, statistics, flags, and optimization hints
3. **Target Analysis** tab — select and confirm a target variable; run health audit
4. **EDA / Visualizations / Cleaning** tabs — check processes from the registry, run in parallel
5. **AutoML** tab — train baseline models and compare on a leaderboard
6. **AI Co-Pilot** tab — ask analytical questions in natural language

### Sidebar Settings

| Setting | Description |
|---------|-------------|
| **Sandbox** | Allow the agent to write and execute Python code in a subprocess-isolated sandbox |
| **HITL** | Require user approval before each tool call (approve/reject with full visibility) |

## Running Tests

```bash
# Python (from the repo root, venv activated)
python -m pytest tests/ -v

# Web unit tests
cd web && npm test

# End-to-end smoke test (starts the API with EDA_FAKE_LLM=1 and Vite itself)
cd web && npx playwright install chromium   # first time only
npm run e2e
```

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
| Charts | Altair, Matplotlib |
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
