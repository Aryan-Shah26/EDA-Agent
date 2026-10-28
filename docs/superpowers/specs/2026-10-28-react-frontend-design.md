# React frontend for EDA Agent — design

**Date:** 2026-10-28
**Status:** Approved in brainstorming, pending written-spec review
**Replaces:** the Streamlit UI in `ui/`

## 1. Goal and context

Replace the Streamlit UI with a polished, streaming React frontend backed by a thin FastAPI layer over the existing `src/` package.

| Decision | Choice |
|---|---|
| Audience | Portfolio / demo. Single user at a time, no auth. Polish and demo impact matter most. |
| Deployment | Local only for now. Architecture must allow a single Docker container later without code changes. |
| v1 scope | Feature parity with the Streamlit app **plus** a chat-centric layout where agent tool results render live on a canvas, with streaming. |
| Layout | Split: chat on the left (~38%, resizable), tabbed canvas on the right. |
| Visual style | Dark analyst (Hex/Observable feel): dark-first, monospace numbers, vivid chart colors. |
| Stack | React + Vite + TypeScript frontend; FastAPI backend; SSE for streaming. |

### Out of scope

The backend redesign items from the audit stay on the roadmap and are **not** part of this project: full-data SQL tool, notebook/findings state, sandbox replacement, AutoML correctness fixes, verifier, deep-EDA planner, unbounded chat history. The only backend changes made here are the three listed in §2.3, because the UI depends on them.

## 2. Architecture

### 2.1 Repo layout

```
EDA Agent/
├── src/                  # existing domain code, minimally changed (§2.3)
│   └── tools/summaries.py   # NEW: LLM-facing text summary per result type
├── api/                  # NEW: FastAPI layer over src/
│   ├── main.py           # app factory, routes, static serving of web/dist
│   ├── sessions.py       # in-memory session store
│   ├── schemas.py        # Pydantic request/response models
│   ├── streaming.py      # LangGraph stream -> SSE event mapping
│   └── encoding.py       # JSON-safe encoder (NaN/inf/numpy/timestamps)
├── web/                  # NEW: React + Vite + TypeScript
│   └── src/{api,stores,components,charts,pages,test}
├── ui/                   # Streamlit, kept until parity checklist (§7) passes, then deleted
└── tests/                # existing tests + tests/api/
```

### 2.2 Runtime model

- **Sessions.** One in-memory `Session` per browser tab, holding: `DataContextObject`, dataset file path, compiled graph, `thread_id`, process results, Agent-feed cards, chat transcript, settings (`enable_sandbox`, `enable_hitl`), and a lock guarding the active chat stream. The SQLite checkpointer remains the only persistence. Server restart loses sessions; that is acceptable for a local demo.
- **Uploads** are streamed to disk in chunks (never `getbuffer()` into memory) under a per-session directory in `tempfile.gettempdir()`. A new upload fully resets the session: new `thread_id`, cleared results, feed, chat, target, and domain context. The previous session's temp files are deleted.
- **Dev:** Vite on `:5173` proxies `/api` to FastAPI on `:8000` (no CORS). **Built mode:** FastAPI serves `web/dist` at `/`, so a single process (and later a single container) runs the whole app.

### 2.3 Required changes inside `src/`

1. **Tools return `(summary, artifact)`.** `src/agent/tool_adapter.py` builds every registry tool and the sandbox tool with `response_format="content_and_artifact"`. The tool function returns `(summarize(name, result), result)`. The LLM sees only the summary; the UI receives the full result as the `ToolMessage.artifact`. Summaries live in `src/tools/summaries.py` (§4.2).
2. **Target pipeline is wired.** The API calls `detect_target_candidates` (after profiling) and, on target confirmation, `get_class_counts` + `audit_target_health`, storing the audit in `dco.target.health`.
3. **Chat answers come from the stream.** The final answer of a turn is the last tool-call-free `AIMessage` produced *during that stream*, never a search over the whole checkpointed history. The `ChatMemory` summary injection is removed from the chat path (it never received a `summarize_fn` and did nothing).

## 3. API contract

All routes are under `/api`. `{sid}` is the session id; the frontend keeps it in `sessionStorage`.

### 3.1 Session and dataset

| Method | Route | Body / response |
|---|---|---|
| `POST` | `/sessions` | → `{session_id}` |
| `PATCH` | `/sessions/{sid}/settings` | `{enable_sandbox?, enable_hitl?}` → settings. Graph is rebuilt on next chat turn. |
| `POST` | `/sessions/{sid}/dataset` | multipart file (`.csv`, `.tsv`, `.parquet`, `.json`) → `DatasetProfile` |
| `POST` | `/sessions/{sid}/dataset/sample` | loads the bundled sample dataset → `DatasetProfile` |
| `GET` | `/sessions/{sid}/dataset` | → `DatasetProfile` |
| `POST` | `/sessions/{sid}/context/dictionary` | multipart `.txt`/`.md` → `{mapped: {column: description}}` |
| `POST` | `/sessions/{sid}/context/image` | multipart `.png`/`.jpg`/`.jpeg` → `{label, description}` |

`DatasetProfile` = `{source_name, n_rows, n_cols, columns: ColumnProfile[], flags: Flag[], preview: row[] (10 rows), optimization_hints: {column: hint}, target: TargetStatus}`. `ColumnProfile` mirrors the dataclass, including `description`. Optimization hints reuse the logic of `_get_optimization_insight`, which moves from `ui/dashboard.py` into `api/` (the Streamlit copy is deleted at cut-over).

### 3.2 Target and processes

| Method | Route | Body / response |
|---|---|---|
| `GET` | `/sessions/{sid}/target/candidates` | → `[{column, score, reasons}]` |
| `PUT` | `/sessions/{sid}/target` | `{column}` → `{column, problem_type, health, class_counts}` |
| `GET` | `/processes` | → `[{name, description, cost, category, requires_target, available, unavailable_reason}]` |
| `POST` | `/sessions/{sid}/runs` | `{processes: string[]}` → **SSE** (§3.4) |
| `GET` | `/sessions/{sid}/results` | → `{name: result}` (latest result per process) |

- `problem_type` comes from `infer_problem_type` so the UI and model suggestions agree.
- `available` is `false` for `LLM`-cost processes when `GROQ_API_KEY` is unset and for all `NETWORK`-cost processes (no search provider is wired).
- AutoML is a run of `["run_automl_suite"]`; there is no separate endpoint.
- Context lookups (`llm_context_lookup`) run through `/runs` like any other process.

### 3.3 Chat

| Method | Route | Body / response |
|---|---|---|
| `POST` | `/sessions/{sid}/chat` | `{message}` → **SSE** (§3.4). `409` if a stream is already active for the session. |
| `POST` | `/sessions/{sid}/chat/approval` | `{approved: bool}` → **SSE** of the resumed turn. `409` if no approval is pending. |
| `GET` | `/sessions/{sid}/chat` | → `{messages: [{role, content}], feed: FeedCard[], pending_approval: Call[] \| null}` |

`FeedCard` = `{call_id, name, args, status: "running" | "done" | "error" | "rejected", summary, artifact, duration_ms, created_at}`.

### 3.4 SSE events

**Runs stream:**

| Event | Payload |
|---|---|
| `process_result` | `{name, result, duration_ms}` |
| `process_error` | `{name, message}` |
| `done` | `{}` |

**Chat stream:**

| Event | Payload |
|---|---|
| `token` | `{text}` |
| `tool_start` | `{call_id, name, args}` |
| `tool_end` | `{call_id, name, status: "done" \| "error" \| "rejected", summary, artifact, duration_ms}` |
| `approval_required` | `{calls: [{call_id, name, args}]}`; the stream then ends |
| `message_done` | `{content}` |
| `error` | `{message}` (human-readable; never a raw traceback) |
| `done` | `{}` |

### 3.5 Payloads and encoding

- The `artifact` / `result` is the existing process result dict (`{type: ...}`); no new result format.
- `api/encoding.py` provides one encoder used for every response and SSE event: `NaN`/`±inf` → `null`, numpy scalars/arrays → Python numbers/lists, `datetime`/`Timestamp` → ISO 8601 strings.

### 3.6 Error responses

- Unknown session → `404`; the frontend creates a new session and shows the empty state.
- Bad or unreadable upload, profiling failure → `422 {error}` with the reason.
- Upload over `CONFIG.api.max_upload_mb` (default 1024; a new `ApiConfig` dataclass in `src/config.py`) → `413 {error}`.
- Unhandled exceptions → `500 {error: "Something went wrong on the server"}`; full traceback logged server-side only.

## 4. Backend streaming, summaries, and approvals

### 4.1 Chat event mapping (`api/streaming.py`)

The chat endpoint runs `graph.stream(input, config, stream_mode=["messages", "updates"])` inside an `sse-starlette` `EventSourceResponse`:

- `messages` chunks from the `agent` node with text content → `token`.
- `updates` from `agent` containing `tool_calls` → one `tool_start` per call; a monotonic timer starts per `call_id`.
- `updates` from `tools` → one `tool_end` per `ToolMessage`: `summary = content`, `artifact = artifact`, `status = "error"` if `ToolMessage.status == "error"`, else `"done"`.
- After the stream ends: if `graph.get_state(config).next` contains `human_approval`, emit `approval_required` with the pending calls; otherwise emit `message_done` with the last tool-call-free `AIMessage` produced in this stream, then `done`.
- Every `tool_start`/`tool_end` also creates/updates the session's `FeedCard`; `message_done` and the user message are appended to the session transcript.
- Exceptions inside the stream emit `error` then `done`. Groq rate-limit errors map to "Rate limited by the model provider. Try again in a moment."
- One active chat stream per session (session lock). Client disconnect stops iteration; LangGraph has checkpointed every completed step.

### 4.2 Summaries (`src/tools/summaries.py`)

`summarize(name: str, result) -> str`, capped at 2,000 characters (truncated with a marker). Exceptions and non-dict results summarize as their string form.

| Result `type` | Summary |
|---|---|
| `table` | `note` if present; first 15 rows as compact `col=value` lines; `"N rows total"` |
| `heatmap` | Top 10 column pairs by absolute correlation, with signed values |
| `multi_chart` | Per column: histogram range, peak bin, count of non-empty bins; or top 5 categories for bars |
| `multi_chart_grouped` | Per column: peak bin per class |
| `altair_boxplots` | Per column: median, Q1, Q3, IQR-fence outlier count, computed from the data. **No raw values.** |
| `null_matrix` | Per-column null % in the sampled rows |
| `automl_results` | Task, leaderboard rows, top 5 feature importances |
| `text` | The text, truncated |
| other | Key names and sizes only |

### 4.3 Approvals

- `POST /chat/approval` streams `graph.stream(Command(resume=approved), config, ...)` through the same mapping as §4.1.
- On rejection, the graph's existing rejection path injects `ToolMessage`s; the mapper emits `tool_end` with `status: "rejected"` for those `call_id`s.
- `GET /chat` reports a pending approval (from `graph.get_state`) so a page reload can restore the approval card.

### 4.4 Runs

`/runs` wraps `src.tools.scheduler.run_selected`, yielding events in completion order. An `llm_fn` (fast model) is constructed only if a selected process has `LLM` cost. Results are stored in the session as they arrive. Unknown process names → `422` before streaming starts.

## 5. Frontend

### 5.1 Libraries

React + TypeScript + Vite (current stable majors at implementation time); Tailwind CSS + shadcn/ui (Radix primitives); `react-resizable-panels`; Vega-Lite via `vega-embed`; TanStack Table; Zustand; `@microsoft/fetch-event-source` (POST-capable SSE client); `react-markdown` + `remark-gfm`; `sonner` toasts. All versions pinned in `package.json`.

### 5.2 Screens

**Empty state.** Full-screen drop zone (CSV, TSV, Parquet, JSON) and a "Try a sample dataset" button, which calls `/dataset/sample`. The sample is a synthetic customer-churn CSV (about 5,000 rows, ~14 columns) produced by a new seeded script, `scripts/make_sample_dataset.py`, and committed as `api/sample_data/churn.csv`. It deliberately exercises the app: mixed numeric/categorical/datetime columns, scattered and high nulls, a skewed spend column with outliers, an ID column, a constant column, and a binary `churned` target at roughly 8% positive. (`benchmarks/` is gitignored, so the sample does not depend on it.) Upload and profiling show skeleton loaders.

**Top bar.** Dataset chip (`name · rows · cols · flags`), replace-dataset button, settings popover (sandbox toggle, approval toggle), and "New session".

**Left pane: chat.**
- User messages; agent answers rendered as markdown (GFM tables).
- Inline tool chips per call (`target_correlation_rank · 0.4s`, with status). Clicking a chip opens the Agent feed tab and highlights the card.
- Approval card inline when `approval_required` arrives: tool names, arguments, Approve / Reject.
- Empty chat shows suggested prompts, including a target-aware one when a target is confirmed.
- On a dropped stream: "Connection lost" with a Retry button that resends the user message. No automatic retry.

**Right pane: canvas tabs.**
- **Overview:** stat tiles (rows, columns, % missing cells, flag count); flags list by severity; 10-row preview; column dictionary (type, nulls, min, max, mean, std, distinct, optimization hint, description); domain context section with dictionary upload, image upload (shown only when an API key is set), and the `context` category processes.
- **Target:** candidate list with score and reasons; select and confirm; problem-type badge; class-balance chart from exact counts; health flags and recommendations; regression targets show min/max/mean/std tiles instead; `requires_target` processes as a checklist with a Run button.
- **Analyses:** one tab replacing Streamlit's EDA, Visualizations and Cleaning tabs, with a segmented filter (Statistics · Visuals · Cleaning and features → categories `statistic`, `visualization`, `model_suggestion`). Processes listed as compact rows with a cost badge; `FREE` checked by default, `LLM` unchecked by default; unavailable processes disabled with their reason. Results render as cards in completion order, with skeleton cards while running.
- **AutoML:** Run button, leaderboard, feature-importance chart, "Sample-based baseline" badge.
- **Agent feed:** newest first, one card per agent tool call, showing arguments, duration, status, and a collapsible "What the model saw" section containing the summary. The tab shows an unread count.

### 5.3 Result card and renderers

One `ResultCard` component used everywhere: header (title, cost badge, duration), body chosen by `result.type`, actions (expand, copy JSON, download PNG for charts / CSV for tables). Each card has its own React error boundary.

| `type` | Renderer |
|---|---|
| `heatmap` | Vega-Lite `rect` heatmap with diverging scale, -1 to 1 |
| `multi_chart` | Small multiples; histograms use a **quantitative** x-axis from `bin_edges`; bars for categorical counts |
| `multi_chart_grouped` | Overlaid per-class histograms on shared bins |
| `altair_boxplots` | Vega-Lite boxplots per column |
| `null_matrix` | Vega-Lite `rect` matrix, columns on y-axis |
| `table` | TanStack sortable table; numeric `pct`/`ratio`/`percent` columns formatted as percentages |
| `automl_results` | Leaderboard table and importance bar chart |
| `text` | Markdown |
| other | Collapsible JSON viewer |
| any result with `note` | Note shown as a caption above the body |

### 5.4 Theme

| Token | Value |
|---|---|
| Canvas | `#0f1117` |
| Card surface | `#161a22` |
| Border | `#262a35` |
| Text | `#e6e8ee` |
| Muted text | `#8b93a7` |
| Primary accent / success | emerald `#34d399` |
| Secondary series | violet `#a78bfa` |
| Danger | `#f87171` |
| Warning | `#fbbf24` |

Fonts: Inter for UI, JetBrains Mono for all numbers (tables, tiles, durations, chart axes). A shared Vega config applies the same palette, fonts and transparent backgrounds to every chart.

### 5.5 State

A Zustand store per session holds dataset profile, processes, results, chat messages, feed cards, pending approval, and settings. The server is the source of truth: on load, the app reads `sid` from `sessionStorage` and hydrates via `GET /dataset`, `/results`, `/chat`; a `404` starts a fresh session. Chat SSE events are applied by a pure reducer function `(state, event) => state`.

## 6. Error handling summary

- Per-card error boundaries and per-process error events: one failure never blanks the canvas or a run.
- Request errors show as toasts with the server's `error` message.
- Missing `GROQ_API_KEY` is a capability state, not an error: LLM processes and image upload are disabled with a reason; chat shows a banner explaining it needs a key.
- Chat streams are never auto-retried (tool calls are not idempotent).

## 7. Testing

**Baseline.** Fix the two currently failing tests before other work: `test_build_graph_with_tools` (use a real `StructuredTool` instead of a `MagicMock`) and `test_get_class_counts` (DuckDB infers `yes`/`no` as `BOOLEAN`; assert on `True`/`False`).

**Backend (pytest, FastAPI `TestClient`)** in `tests/api/`:
- Every endpoint against the existing CSV fixtures, including `404`, `409`, `413`, `422` paths.
- `/runs` SSE: parse events; assert completion-order delivery and per-process error isolation.
- Chat SSE with LangChain's `GenericFakeChatModel` scripted to emit tool calls: normal turn, approval pause, approve-resume, reject-resume. Asserts `message_done` content is from the current turn.
- `summaries.py`: every type stays ≤ 2,000 chars; box-plot summaries contain no raw sample values.
- `encoding.py`: `NaN`, `inf`, numpy scalars, timestamps.

**Frontend (Vitest + React Testing Library):**
- `scripts/dump_fixtures.py` runs every registered `FREE` process on the sample dataset and writes payloads to `web/src/test/fixtures/`; each renderer is tested against them.
- Chat reducer: event sequences → expected messages, feed cards, and approval state.

**End-to-end (Playwright, one smoke test):** with `EDA_FAKE_LLM=1` (test-only flag that makes `get_llm` return a scripted fake model): load sample dataset → Overview renders → run free analyses → send a chat message and see a feed card and an answer.

## 8. Dev workflow

- Python deps added: `fastapi`, `uvicorn[standard]`, `sse-starlette`, `python-multipart`.
- `npm run dev` in `web/` starts Vite and `uvicorn api.main:app --reload` together (via `concurrently`).
- `npm run build` produces `web/dist`; `uvicorn api.main:app` then serves the full app.
- README run instructions updated; devcontainer forwards ports 5173 and 8000 and drops the Streamlit post-attach command at cut-over.

## 9. Streamlit cut-over: parity checklist

`ui/` is deleted, with the `streamlit` dependency, in one commit once every item below works in the new frontend:

- [x] Upload CSV / Parquet and profile
- [x] Dataset overview: row/column counts, flags, sample preview
- [x] Column dictionary with optimization hints
- [x] Data dictionary upload mapped to column descriptions
- [x] Image context upload with vision description (verified in fake mode: the configured Groq vision model, `llama-4-scout-17b-16e-instruct`, is no longer served for our key)
- [x] LLM context lookup
- [x] Target selection and confirmation
- [x] Target processes checklist and run
- [x] Statistics processes checklist and run
- [x] Visualization processes checklist and run
- [x] Cleaning and feature-engineering processes checklist and run
- [x] AutoML run with leaderboard and feature importance
- [x] Chat with the agent
- [x] Human-in-the-loop approve / reject
- [x] Sandbox toggle (setting round-trips to the server; sandboxed code execution itself not exercised, see known `max_memory_mb` issue)
