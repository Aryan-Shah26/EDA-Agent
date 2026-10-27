# React Frontend Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the Streamlit UI with a dark, streaming React frontend (chat + canvas split layout) served by a thin FastAPI layer over the existing `src/` package.

**Architecture:** `api/` wraps `src/` with REST + SSE endpoints and an in-memory per-tab session store. Agent tools switch to LangChain's `content_and_artifact` format so the LLM receives short text summaries while the UI receives full result payloads. `web/` is a Vite + React + TypeScript SPA that renders every result type with Vega-Lite and applies chat SSE events through a pure reducer.

**Tech Stack:** Python 3.11, FastAPI, sse-starlette, LangGraph 1.2, LangChain Core 1.4, DuckDB, pytest · React, TypeScript, Vite, Tailwind CSS, shadcn/ui, react-resizable-panels, vega-embed, TanStack Table, Zustand, @microsoft/fetch-event-source, react-markdown + remark-gfm, sonner, Vitest, React Testing Library, Playwright.

**Spec:** `docs/superpowers/specs/2026-10-28-react-frontend-design.md` — read it before starting any task; section numbers below (§) refer to it.

## Global Constraints

- All HTTP routes live under `/api`. FastAPI runs on port `8000`, Vite on `5173`, Vite proxies `/api` → `http://localhost:8000` (no CORS middleware).
- Python commands use the repo venv: `venv/Scripts/python -m pytest ...` (Windows). Tests must never call Groq; inject `ScriptedChatModel` (Task 3).
- Every API response and SSE payload goes through `api/encoding.py`: `NaN`/`±inf` → `null`, numpy scalars/arrays → Python numbers/lists, `datetime`/`Timestamp` → ISO 8601 strings.
- LLM-facing tool summaries are capped at `2000` characters (`MAX_SUMMARY_CHARS`).
- Upload limit: `CONFIG.api.max_upload_mb`, default `1024`. Accepted dataset extensions: `.csv`, `.tsv`, `.parquet`, `.json`. Dictionary: `.txt`, `.md`. Images: `.png`, `.jpg`, `.jpeg`.
- Dataset preview is `10` rows. Table summaries list the first `15` rows. Heatmap summaries list the top `10` pairs.
- Error bodies are `{"error": "<human-readable message>"}`; tracebacks are logged server-side only.
- Frontend theme tokens (exact): canvas `#0f1117`, card `#161a22`, border `#262a35`, text `#e6e8ee`, muted `#8b93a7`, accent `#34d399`, secondary series `#a78bfa`, danger `#f87171`, warning `#fbbf24`. Fonts: Inter (UI), JetBrains Mono (all numbers).
- UI copy is sentence case. `LLM`-cost processes are unchecked by default; `FREE` ones checked.
- Chat streams are never retried automatically.
- Frontend dependencies: use current stable majors at implementation time and commit `package-lock.json`.
- Never `git add` the stray `%SystemDrive%/` directory or `.env`.

## Review Focus

1. **Column names containing `.`, `[`, `]`, spaces, or quotes** (e.g. `price.usd`, `Survived [y/n]`): Vega-Lite treats `.` and `[]` in field names as nested paths, so charts silently render empty. Expected: every chart renders these columns. → Test added in Task 14.
2. **Very wide datasets (200+ columns):** heatmap, null matrix, and small multiples become unreadable and slow. Expected: heatmap/null matrix cap at 40 columns, small multiples render the first 24 charts, each with a "Showing N of M columns" note. → Test added in Task 14.
3. **Replacing the dataset while a run or chat stream is in flight:** events from the old dataset land in the new session state. Expected: the frontend aborts in-flight streams on reset and discards events from an older generation; the backend stops emitting for a stale generation. → Tests added in Task 5 (backend) and Task 13 (frontend).
4. **Boolean / datetime / numeric target columns:** class-count keys like `True`, `1.0`, or timestamps are not valid JSON object keys. Expected: `class_counts` keys are `str(key)` and the response is valid JSON. → Test added in Task 7.
5. **No `GROQ_API_KEY` set:** `get_llm` raises `EnvironmentError` at graph build. Expected: chat streams an `error` event "Chat needs a GROQ_API_KEY in your .env file." then `done`; the app never 500s. → Test added in Task 10.

---

## File structure

**Backend (new)**
- `api/__init__.py`
- `api/main.py` — `create_app()`, router registration, error handlers, static `web/dist` mount.
- `api/sessions.py` — `Session`, `Settings`, `SessionStore`, `SessionNotFound`.
- `api/schemas.py` — Pydantic request/response models.
- `api/encoding.py` — JSON-safe encoding + `SafeJSONResponse` + `sse(event, payload)`.
- `api/profile.py` — `build_profile()`, `optimization_hint()` (moved from `ui/dashboard.py`).
- `api/llm.py` — `LLMFactory` type, `default_llm_factory`, `llm_available()`, `make_llm_fn()`, `get_session_graph()`.
- `api/streaming.py` — `ChatEventMapper`, `stream_chat()`.
- `api/routes/{sessions,dataset,target,processes,context,chat}.py` — one router per resource (refines spec §2.1's "routes in main.py" into focused files).
- `api/sample_data/churn.csv` — committed sample dataset.
- `scripts/make_sample_dataset.py`, `scripts/dump_fixtures.py`.

**Backend (modified)**
- `src/config.py` — `ApiConfig`.
- `src/tools/summaries.py` (new), `src/agent/tool_adapter.py`, `src/agent/fake_llm.py` (new), `src/agent/llm_router.py`, `src/tools/rag_tools.py`.
- `requirements.txt`.
- `tests/test_all.py` (two fixes), `tests/api/` (new).

**Frontend (new, under `web/`)**
- `src/api/{types.ts,client.ts,sse.ts}`
- `src/stores/{session.ts,chatReducer.ts}`, `src/hooks/useRun.ts`
- `src/charts/{theme.ts,fields.ts,registry.tsx}` and `src/charts/renderers/*.tsx`
- `src/components/{TopBar,SettingsPopover,EmptyState,ResultCard,CardErrorBoundary,ProcessChecklist,StatTile,DataTable}.tsx`
- `src/pages/{OverviewTab,TargetTab,AnalysesTab,AutomlTab,AgentFeedTab,ChatPane}.tsx`
- `src/App.tsx`, `src/main.tsx`, `src/index.css`
- `src/test/fixtures/*.json`, `e2e/smoke.spec.ts`, `playwright.config.ts`

---

### Task 0: Baseline — commit existing work, green test suite, backend deps

**Files:**
- Modify: `tests/test_all.py:214-218` (`test_get_class_counts`), `tests/test_all.py:646-652` (`test_build_graph_with_tools`)
- Modify: `requirements.txt`, `.gitignore`

- [ ] **Step 1: Commit the pre-existing working-tree changes as their own commit (only with the user's OK)**

```bash
git add -u && git add src/observability.py
git commit -m "chore: snapshot in-progress work before frontend migration"
```
Expected: `git status --short` shows only `?? %SystemDrive%/`.

- [ ] **Step 2: Fix `test_get_class_counts`** — DuckDB infers `yes`/`no` as `BOOLEAN`. Assert `counts[True] == 50 and counts[False] == 50`.

- [ ] **Step 3: Fix `test_build_graph_with_tools`** — replace the `MagicMock` tool with a real tool:

```python
from langchain_core.tools import StructuredTool
mock_tool = StructuredTool.from_function(func=lambda: "ok", name="test_tool", description="test")
```

- [ ] **Step 4: Add backend deps** to `requirements.txt`: `fastapi`, `uvicorn[standard]`, `sse-starlette`, `python-multipart`, `httpx`. Add `%SystemDrive%/` and `web/node_modules/`, `web/dist/`, `web/test-results/`, `web/playwright-report/` to `.gitignore`. Run `venv/Scripts/python -m pip install -r requirements.txt`.

- [ ] **Step 5: Run the full suite**

Run: `venv/Scripts/python -m pytest tests/ -q`
Expected: `101 passed`

- [ ] **Step 6: Commit**

```bash
git add tests/test_all.py requirements.txt .gitignore
git commit -m "test: fix two stale tests; add FastAPI deps"
```

---

### Task 1: LLM-facing result summaries

**Files:**
- Create: `src/tools/summaries.py`
- Test: `tests/test_summaries.py`

**Interfaces:**
- Produces: `MAX_SUMMARY_CHARS: int = 2000`; `summarize(name: str, result: Any) -> str`.

- [ ] **Step 1: Write failing tests** — one per row of spec §4.2:

```python
from src.tools.summaries import summarize, MAX_SUMMARY_CHARS

def test_table_lists_first_15_rows_and_total():
    rows = [{"column": f"c{i}", "null_pct": i / 100} for i in range(40)]
    s = summarize("missingness_report", {"type": "table", "data": rows})
    assert "c14" in s and "c15" not in s and "40 rows total" in s

def test_table_includes_note():
    s = summarize("x", {"type": "table", "data": [], "note": "no target set"})
    assert "no target set" in s

def test_heatmap_top_10_pairs_by_abs_value():
    cols = [f"v{i}" for i in range(6)]
    m = [[1.0 if i == j else 0.01 * (i + j) for j in range(6)] for i in range(6)]
    m[0][5] = m[5][0] = -0.95
    s = summarize("correlation_matrix", {"type": "heatmap", "columns": cols, "matrix": m})
    assert s.index("v0") < s.index("v3")      # strongest pair listed first
    assert "-0.95" in s and s.count("\n") <= 11

def test_boxplots_have_stats_but_no_raw_values():
    data = {"amount": [1.0, 2.0, 3.0, 4.0, 1000.123456]}
    s = summarize("box_plots", {"type": "altair_boxplots", "data": data})
    assert "median" in s and "outliers=1" in s and "1000.123456" not in s

def test_null_matrix_reports_pct_per_column():
    s = summarize("nullity_matrix", {"type": "null_matrix", "data": {"a": [0, 1, 1, 0]}, "rows": 4})
    assert "a" in s and "50.0%" in s

def test_automl_lists_leaderboard_and_top_features():
    r = {"type": "automl_results", "task": "Classification",
         "leaderboard": [{"Model": "Random Forest", "Accuracy": 0.9}],
         "feature_importance": [{"Feature": f"f{i}", "Importance": 1 / (i + 1)} for i in range(8)]}
    s = summarize("run_automl_suite", r)
    assert "Random Forest" in s and "f4" in s and "f5" not in s

def test_multi_chart_and_grouped():
    hist = {"kind": "histogram", "counts": [0, 5, 9, 0], "bin_edges": [0, 1, 2, 3, 4]}
    assert "peak" in summarize("distribution_summary", {"type": "multi_chart", "data": {"age": hist}})
    g = {"kind": "grouped_histogram", "bin_edges": [0, 1, 2], "class_counts": {"0": [3, 1], "1": [0, 4]}}
    assert "class 1" in summarize("feature_vs_target_distributions", {"type": "multi_chart_grouped", "data": {"age": g}})

def test_everything_is_capped():
    huge = {"type": "text", "data": "x" * 50_000}
    assert len(summarize("t", huge)) <= MAX_SUMMARY_CHARS

def test_exception_and_unknown_type():
    assert "boom" in summarize("t", ValueError("boom"))
    assert "keys" in summarize("t", {"type": "mystery", "payload": [1, 2, 3]})
```

- [ ] **Step 2: Run to verify failure** — `venv/Scripts/python -m pytest tests/test_summaries.py -q` → FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `summarize(name, result) -> str`** in `src/tools/summaries.py`: dispatch on `result["type"]` to one private helper per type in §4.2; prefix with `note` when present; truncate the final string to `MAX_SUMMARY_CHARS` with a trailing `"… [truncated]"`. Box-plot stats use `numpy.percentile` on non-null values, outliers counted outside 1.5×IQR fences; format numbers with 4 significant figures (`f"{v:.4g}"`). Grouped histograms report `class <label>: peak bin [lo, hi)` per class.

- [ ] **Step 4: Run** — same command → PASS.

- [ ] **Step 5: Commit** — `git add src/tools/summaries.py tests/test_summaries.py && git commit -m "feat: LLM-facing summaries for every result type"`

---

### Task 2: Tools return (summary, artifact)

**Files:**
- Modify: `src/agent/tool_adapter.py:29-47` (`_make_tool`), `src/agent/tool_adapter.py:58-98` (`build_sandbox_tool`)
- Test: `tests/test_tool_artifacts.py`

**Interfaces:**
- Consumes: `summarize` (Task 1).
- Produces: every tool from `build_tools_for_session` / `build_sandbox_tool` is built with `response_format="content_and_artifact"`. Invoked via a `ToolCall`, it returns a `ToolMessage` whose `content` is the summary and `artifact` is the result dict. Sandbox artifact shape: `{"type": "sandbox_result", "code": str, "success": bool, "result": Any, "stdout": str, "error": str | None, "violations": list[str]}`.

- [ ] **Step 1: Write failing tests**

```python
from langchain_core.messages import ToolMessage
import src.bootstrap  # noqa: F401
from src.agent.tool_adapter import build_tools_for_session, build_sandbox_tool

def _call(tool, args=None):
    return tool.invoke({"type": "tool_call", "name": tool.name, "args": args or {}, "id": "c1"})

def test_registry_tool_returns_summary_and_artifact(sample_dco):
    tool = next(t for t in build_tools_for_session(sample_dco) if t.name == "box_plots")
    msg = _call(tool)
    assert isinstance(msg, ToolMessage)
    assert msg.artifact["type"] == "altair_boxplots"
    assert len(msg.content) <= 2000 and "median" in msg.content

def test_sandbox_tool_artifact_shape(sample_dco):
    msg = _call(build_sandbox_tool(sample_dco), {"code": "result = int(df.shape[0])"})
    assert msg.artifact["type"] == "sandbox_result"
    assert msg.artifact["success"] is True and msg.artifact["code"].startswith("result")
    assert "100" in msg.content

def test_sandbox_violation_is_reported(sample_dco):
    msg = _call(build_sandbox_tool(sample_dco), {"code": "import os"})
    assert msg.artifact["success"] is False and "security" in msg.content.lower()
```

- [ ] **Step 2: Run** — `venv/Scripts/python -m pytest tests/test_tool_artifacts.py -q` → FAIL (content is a dict/str, no artifact).

- [ ] **Step 3: Implement** — in `_make_tool`, `_run()` returns `(summarize(spec.name, result), result)` and passes `response_format="content_and_artifact"`. In `build_sandbox_tool`, `_run(code)` returns `(text, artifact)` where `text` keeps today's strings ("Code rejected (security): …", "Execution failed: …", or the JSON result) and `artifact` follows the shape above.

- [ ] **Step 4: Run** — new tests plus `tests/test_all.py::TestToolAdapter` → PASS.

- [ ] **Step 5: Commit** — `git add src/agent/tool_adapter.py tests/test_tool_artifacts.py && git commit -m "feat: tools return summary for the LLM and artifact for the UI"`

---

### Task 3: Scripted fake LLM

**Files:**
- Create: `src/agent/fake_llm.py`
- Modify: `src/agent/llm_router.py` (`get_llm`)
- Test: `tests/test_fake_llm.py`

**Interfaces:**
- Produces: `class ScriptedChatModel(GenericFakeChatModel)` with `disable_streaming: bool = True` and `bind_tools(self, tools, **kwargs) -> "ScriptedChatModel"` returning `self`. Construct with `ScriptedChatModel(messages=iter([...AIMessage]))`. `default_script() -> list[AIMessage]`: message 1 calls tool `missingness_report` (`id="demo_call"`), message 2 is the text "The column with the most missing values is listed first in the missingness report." `get_llm(task)` returns `ScriptedChatModel(messages=itertools.cycle(default_script()))` when `os.getenv("EDA_FAKE_LLM") == "1"`, for any task.

> `disable_streaming=True` is required: `GenericFakeChatModel`'s streaming path drops tool-call-only messages and LangGraph then raises "No generations found in stream" (verified on langchain-core 1.4.8).

- [ ] **Step 1: Write failing tests** — (a) a 2-message script drives a `build_graph(llm=ScriptedChatModel(...), tools=[real tool])` run (input `{"messages": [HumanMessage("hi")], "dco": minimal_dco}`, since `agent_node` reads `state["dco"]`) to completion and the final message content equals the scripted text. (b) With `monkeypatch.setenv("EDA_FAKE_LLM", "1")` and `GROQ_API_KEY` unset, `get_llm("reasoning")` returns a `ScriptedChatModel`.

- [ ] **Step 2: Run** — `venv/Scripts/python -m pytest tests/test_fake_llm.py -q` → FAIL.

- [ ] **Step 3: Implement** both files per the interface.

- [ ] **Step 4: Run** → PASS.

- [ ] **Step 5: Commit** — `git add src/agent/fake_llm.py src/agent/llm_router.py tests/test_fake_llm.py && git commit -m "feat: scripted fake chat model for tests and EDA_FAKE_LLM demo mode"`

---

### Task 4: API config and JSON-safe encoding

**Files:**
- Modify: `src/config.py`
- Create: `api/__init__.py`, `api/encoding.py`
- Test: `tests/api/__init__.py`, `tests/api/test_encoding.py`

**Interfaces:**
- Produces: `ApiConfig(max_upload_mb: int = 1024, session_root: str = <tempfile.gettempdir()>/eda_agent_sessions)`, exposed as `CONFIG.api`. `to_jsonable(obj: Any) -> Any`; `dumps(obj: Any) -> str` (strict JSON, `allow_nan=False`); `class SafeJSONResponse(JSONResponse)` whose `render` uses `dumps`; `sse(event: str, payload: Any) -> dict` returning `{"event": event, "data": dumps(payload)}` for sse-starlette.

- [ ] **Step 1: Write failing tests** — `dumps({"a": float("nan"), "b": float("inf"), "c": np.int64(3), "d": np.array([1.5, np.nan]), "e": pd.Timestamp("2026-01-02"), "f": datetime.date(2026, 1, 2), True: 1})` parses with `json.loads` to `{"a": None, "b": None, "c": 3, "d": [1.5, None], "e": "2026-01-02T00:00:00", "f": "2026-01-02", "True": 1}`. `CONFIG.api.max_upload_mb == 1024`.

- [ ] **Step 2: Run** — `venv/Scripts/python -m pytest tests/api/test_encoding.py -q` → FAIL.

- [ ] **Step 3: Implement** — `to_jsonable` recurses through dicts (keys → `str` when not already `str`), lists/tuples/sets, numpy arrays (`.tolist()` then recurse), numpy scalars (`.item()`), floats (non-finite → `None`), `pd.Timestamp`/`datetime`/`date` (`.isoformat()`), `pd.NA`/`NaT` → `None`; anything else unknown → `str(obj)`.

- [ ] **Step 4: Run** → PASS.

- [ ] **Step 5: Commit** — `git add src/config.py api/ tests/api/ && git commit -m "feat: API config and JSON-safe encoding"`

---

### Task 5: Session store, app factory, settings

**Files:**
- Create: `api/sessions.py`, `api/schemas.py`, `api/main.py`, `api/routes/__init__.py`, `api/routes/sessions.py`
- Test: `tests/api/conftest.py`, `tests/api/test_sessions.py`

**Interfaces:**
- Produces:
  - `Settings(enable_sandbox: bool = False, enable_hitl: bool = False)` (dataclass).
  - `Session` dataclass: `id: str`, `dir: Path`, `thread_id: str`, `generation: int = 0`, `settings: Settings`, `dco: DataContextObject | None`, `dataset_path: str | None`, `results: dict[str, Any]`, `feed: dict[str, dict]` (insertion-ordered by `call_id`), `messages: list[dict]` (`{"role", "content"}`), `pending_calls: list[dict]`, `graph: Any | None`, `graph_key: tuple | None`, `chat_lock: threading.Lock`.
  - `class SessionNotFound(KeyError)`.
  - `SessionStore(root: str)`: `create() -> Session`; `get(sid: str) -> Session` (raises `SessionNotFound`); `reset_dataset(session) -> None` — increments `generation`, new `thread_id`, clears `dco`, `dataset_path`, `results`, `feed`, `messages`, `pending_calls`, `graph`, `graph_key`; deletes files under `session.dir` with `shutil.rmtree(..., ignore_errors=True)` and recreates the dir.
  - `create_app(store: SessionStore | None = None, llm_factory: LLMFactory | None = None, checkpointer: BaseCheckpointSaver | None = None) -> FastAPI`; stores all three on `app.state` (`checkpointer` defaults to `get_checkpointer()`). Tests pass `langgraph.checkpoint.memory.InMemorySaver()` so nothing is written to `/tmp` (which resolves to `C:	mp` on Windows). Dependency `get_session(sid, request) -> Session`.
  - Routes: `POST /api/sessions` → `{"session_id"}`; `PATCH /api/sessions/{sid}/settings` (body `SettingsIn{enable_sandbox?: bool, enable_hitl?: bool}`) → `SettingsOut`.
  - Error handlers: `SessionNotFound` → `404 {"error": "Session not found"}`; `RequestValidationError` → `422 {"error": <first message>}`; any other exception → `500 {"error": "Something went wrong on the server"}` with `logging.exception`.
  - If `web/dist/index.html` exists, mount `StaticFiles(directory="web/dist", html=True)` at `/` after the API routers.
- `tests/api/conftest.py` provides: `client` fixture (`TestClient(create_app(SessionStore(str(tmp_path)), llm_factory=..., checkpointer=InMemorySaver()))` where `llm_factory` is overridable via a `scripted_llm` fixture), `sid` fixture (creates a session), and `parse_sse(response) -> list[tuple[str, dict]]`, which parses `event:`/`data:` lines of a `client.stream(...)` response.

- [ ] **Step 1: Write failing tests** — create returns a UUID string; settings PATCH round-trips and partial PATCH keeps other fields; unknown sid → 404 with body `{"error": "Session not found"}`; `reset_dataset` increments `generation`, changes `thread_id`, empties `feed`, and does not raise when a file inside `session.dir` is held open (open a file handle in the test before calling — Windows lock case).

- [ ] **Step 2: Run** — `venv/Scripts/python -m pytest tests/api/test_sessions.py -q` → FAIL.

- [ ] **Step 3: Implement** per the interfaces. Changing settings sets `session.graph = None` so the next chat rebuilds it.

- [ ] **Step 4: Run** → PASS.

- [ ] **Step 5: Commit** — `git add api tests/api && git commit -m "feat: FastAPI app factory, session store, settings endpoint"`

---

### Task 6: Dataset upload, sample dataset, profile

**Files:**
- Create: `api/profile.py`, `api/routes/dataset.py`, `scripts/make_sample_dataset.py`, `api/sample_data/churn.csv`
- Modify: `api/schemas.py`, `api/main.py`
- Test: `tests/api/test_dataset.py`

**Interfaces:**
- Consumes: `SessionStore.reset_dataset` (Task 5), `profile_dataset`, `detect_target_candidates`.
- Produces:
  - `optimization_hint(prof: ColumnProfile, sample_series: pd.Series | None) -> str`, moved verbatim in behaviour from `ui/dashboard.py:_get_optimization_insight`.
  - `build_profile(session: Session) -> DatasetProfile` (schema per spec §3.1, `preview` = first 10 rows of the reservoir sample via `pd.read_parquet`).
  - Routes: `POST /api/sessions/{sid}/dataset` (multipart `file`), `POST /api/sessions/{sid}/dataset/sample`, `GET /api/sessions/{sid}/dataset` (404 `{"error": "No dataset loaded"}` when none).
  - Pipeline for both POSTs: `reset_dataset` → write the file to `session.dir / <original filename>` in 1 MiB chunks, aborting with 413 when it exceeds `CONFIG.api.max_upload_mb` → `profile_dataset(path, sample_dir=str(session.dir / "samples"))` → `dco.target.candidates = detect_target_candidates(dco)` → `build_profile`.
- `scripts/make_sample_dataset.py`: seeded (`numpy.random.default_rng(42)`), 5,000 rows, columns `customer_id` (unique), `signup_date` (dates), `plan` (4 categories), `region` (6), `monthly_spend` (lognormal, a few extreme outliers), `tenure_months`, `support_tickets` (Poisson), `last_login_days` (~12% null), `discount_code` (~70% null), `satisfaction_score` (1–5), `referrals`, `is_internal` (constant `0`), `country_code` (~40 categories), `churned` (binary, ~8% positive, correlated with tickets/tenure/satisfaction). Writes `api/sample_data/churn.csv`.

- [ ] **Step 1: Generate the sample** — `venv/Scripts/python scripts/make_sample_dataset.py` → file exists, 5,000 data rows.

- [ ] **Step 2: Write failing tests** — upload `sample_csv` (conftest) → 200 with `n_rows == 100`, `len(preview) == 10`, `target.candidates[0]["column"]` present, `optimization_hints["age"] == "Downcast to uint8"`; `.xlsx` upload → 422; upload with `CONFIG.api.max_upload_mb` monkeypatched to `0` → 413; a second upload clears `results` and gives a new `thread_id` (check via the session store); sample endpoint → `source_name` ends with `churn.csv` and flags include `constant_column` for `is_internal`; GET before any upload → 404 `"No dataset loaded"`. A CSV with a header containing a quote (`'a"b'`) → 422 with a readable error, not 500.

- [ ] **Step 3: Run** — `venv/Scripts/python -m pytest tests/api/test_dataset.py -q` → FAIL.

- [ ] **Step 4: Implement.** DuckDB/profiling exceptions → `422 {"error": f"Couldn't read this file: {exc}"}`.

- [ ] **Step 5: Run** → PASS.

- [ ] **Step 6: Commit** — `git add api scripts/make_sample_dataset.py api/sample_data/churn.csv tests/api && git commit -m "feat: dataset upload, sample dataset, and profile endpoints"`

---

### Task 7: Target candidates and confirmation

**Files:**
- Create: `api/routes/target.py`
- Modify: `api/schemas.py`, `api/main.py`
- Test: `tests/api/test_target.py`

**Interfaces:**
- Produces: `GET /api/sessions/{sid}/target/candidates` → `list[{column, score, reasons}]`. `PUT /api/sessions/{sid}/target` (body `TargetIn{column: str}`) → `TargetConfirmed{column, problem_type, health, class_counts: dict[str, int] | None}`. Confirmation sets `dco.target.column`, `confirmed_by_user=True`. For `problem_type` in `{"binary_classification", "multiclass_classification"}`: `class_counts = get_class_counts(...)`, `health = audit_target_health(dco, column, class_counts)`. Otherwise: `class_counts = None`, `health = audit_target_health(dco, column)`. Stores `dco.target.health = health`. Unknown column → 422 `{"error": "Unknown column: <name>"}`.

- [ ] **Step 1: Write failing tests** — confirm `is_fraud` on `sample_csv` → `problem_type == "binary_classification"`, `class_counts == {"0": 96, "1": 4}`, a `sparse_target` flag present in `health["flags"]`. **Review Focus #4:** confirm `target` (DuckDB `BOOLEAN`) → `class_counts == {"True": 50, "False": 50}` and the raw response body passes `json.loads`. Confirm `salary` → `problem_type == "regression"`, `class_counts is None`. Unknown column → 422. After confirming, `GET /dataset` shows `target.confirmed_by_user == True`.

- [ ] **Step 2: Run** — `venv/Scripts/python -m pytest tests/api/test_target.py -q` → FAIL.

- [ ] **Step 3: Implement** — stringify `class_counts` keys with `str(k)` before returning and before passing to the audit (the audit uses keys only as labels).

- [ ] **Step 4: Run** → PASS.

- [ ] **Step 5: Commit** — `git commit -m "feat: target candidates and confirmation with health audit"` (add the new files first).

---

### Task 8: Process listing, runs SSE, results

**Files:**
- Create: `api/llm.py`, `api/routes/processes.py`
- Modify: `api/schemas.py`, `api/main.py`
- Test: `tests/api/test_runs.py`

**Interfaces:**
- Produces:
  - `LLMFactory = Callable[[str], BaseChatModel]`; `default_llm_factory(task: str) -> BaseChatModel` (= `get_llm`); `llm_available() -> bool` (`GROQ_API_KEY` set or `EDA_FAKE_LLM == "1"`); `make_llm_fn(factory: LLMFactory) -> Callable[[str], str]` (fast model, returns `.content`).
  - `GET /api/processes` → `list[ProcessOut{name, description, cost, category, requires_target, available, unavailable_reason}]`. `NETWORK` → `available=False`, reason `"No search provider is configured"`. `LLM` without `llm_available()` → reason `"Needs a GROQ_API_KEY in your .env file"`. When the app was created with an explicit `llm_factory`, treat LLM as available (tests).
  - `POST /api/sessions/{sid}/runs` (body `RunIn{processes: list[str]}`) → SSE via `EventSourceResponse`: `process_result {name, result, duration_ms}` | `process_error {name, message}` per process in completion order, then `done {}`. Unknown name → 422 before streaming. No dataset → 404 `"No dataset loaded"`. `requires_target` process without a confirmed target → `process_error` "Confirm a target first". Each result is stored in `session.results[name]`. Captures `session.generation` at start; if it changes mid-run, stops emitting and sends `done`.
  - `GET /api/sessions/{sid}/results` → `dict[name, result]`.

- [ ] **Step 1: Write failing tests** — run `["missingness_report", "correlation_matrix"]` on an uploaded `sample_csv` → events parsed with `parse_sse` contain both `process_result`s and end with `done`; `GET /results` has both keys. A process monkeypatched to raise → `process_error` with its message while the other still succeeds. Unknown name → 422. `GET /processes` with no key and no factory → `context_aware_cleaning_plan` has `available == False`.

- [ ] **Step 2: Run** — `venv/Scripts/python -m pytest tests/api/test_runs.py -q` → FAIL.

- [ ] **Step 3: Implement** — wrap `run_selected(names, **kwargs)`. Build `llm_fn` only when a selected spec has `ProcessCost.LLM`. Map exceptions to `str(exc)`.

- [ ] **Step 4: Run** → PASS.

- [ ] **Step 5: Commit** — `git commit -m "feat: process listing, streaming runs, cached results"` (add new files first).

---

### Task 9: Domain context endpoints

**Files:**
- Create: `api/routes/context.py`
- Modify: `src/tools/rag_tools.py` (`parse_domain_dictionary`), `api/main.py`
- Test: `tests/api/test_context.py`

**Interfaces:**
- Produces: `parse_domain_dictionary(text_content: str, columns: list, llm_fn: Callable[[str], str] | None = None) -> dict` (default keeps today's behaviour via `get_llm("fast")`). `POST /api/sessions/{sid}/context/dictionary` (multipart `.txt`/`.md`, UTF-8) → `{"mapped": {column: description}}`, and sets `dco.columns[c].description` for mapped columns that exist. `POST /api/sessions/{sid}/context/image` (multipart `.png`/`.jpg`/`.jpeg`) → `{"label": filename, "description": str}` via `describe_image` + `build_groq_vision_fn(llm_factory("vision"))` + `attach_image_context`. Without `llm_available()` (and no injected factory) both → `422 {"error": "Needs a GROQ_API_KEY in your .env file"}`.

- [ ] **Step 1: Write failing tests** — with a scripted factory whose model returns `'{"age": "Customer age in years"}'`, the dictionary upload maps `age` and the dataset GET shows that description. Image upload with a scripted vision model returning "A bar chart" → description returned and present in `dco.external_context["images"]`. Wrong extension → 422.

- [ ] **Step 2: Run** — `venv/Scripts/python -m pytest tests/api/test_context.py -q` → FAIL.

- [ ] **Step 3: Implement.**

- [ ] **Step 4: Run** → PASS.

- [ ] **Step 5: Commit** — `git commit -m "feat: data dictionary and image context endpoints"` (add new files first).

---

### Task 10: Chat streaming (normal turns)

**Files:**
- Create: `api/streaming.py`, `api/routes/chat.py`
- Modify: `api/llm.py` (add `get_session_graph`), `api/schemas.py`, `api/main.py`
- Test: `tests/api/test_chat.py`

**Interfaces:**
- Consumes: `build_tools_for_session`, `build_graph`, `get_checkpointer`, `ScriptedChatModel`.
- Produces:
  - `get_session_graph(session: Session, factory: LLMFactory, checkpointer: BaseCheckpointSaver) -> CompiledStateGraph`: cache key `(session.generation, enable_sandbox, enable_hitl)`. Builds tools with `llm_fn=make_llm_fn(factory)` and `sandbox_fix_fn` when the sandbox is enabled (strip leading/trailing ```` ``` ```` fences from the fix model's reply), and `build_graph(llm=factory("reasoning"), tools, checkpointer=checkpointer, enable_hitl=...)` with `app.state.checkpointer`.
  - `ChatEventMapper(session: Session)`: `on_chunk(mode: str, chunk) -> list[tuple[str, dict]]` and `finish(graph, config) -> list[tuple[str, dict]]`. Rules (verified against LangGraph 1.2):
    - `mode == "messages"`: `chunk = (msg, meta)`. Emit `token {text}` only when `meta["langgraph_node"] == "agent"` and `msg` is an `AIMessage`/`AIMessageChunk` with non-empty string `content`. Ignore `ToolMessage`s here; the tools node also emits on this channel.
    - `mode == "updates"`, node `agent`: for each `tool_calls` entry, emit `tool_start {call_id, name, args}` (unless HITL is enabled; see Task 11), start a `time.monotonic()` timer, and upsert `session.feed[call_id]` with status `running`. Remember the last tool-call-free `AIMessage` produced in this stream as the turn's answer.
    - `mode == "updates"`, node `tools`: for each `ToolMessage`, emit `tool_end {call_id, name, status, summary=content, artifact, duration_ms}`. `status` is `"error"` when `msg.status == "error"`, otherwise `"done"` (LangGraph reports success as `"success"`). Update the feed card.
    - `finish`: if `"human_approval"` is in `graph.get_state(config).next`, see Task 11; otherwise emit `message_done {content}` with the remembered answer (or `"(no response)"`), append `{"role": "assistant", "content": ...}` to `session.messages`, then `done {}`.
  - `stream_chat(session, graph, graph_input, config) -> Iterator[dict]`: runs `graph.stream(graph_input, config, stream_mode=["messages", "updates"])` through the mapper and yields `sse(...)` dicts. Exceptions → `error {message}` then `done`; Groq rate-limit errors (`"rate_limit"` or status 429 in the message) → "Rate limited by the model provider. Try again in a moment." Stops if `session.generation` changes.
  - `POST /api/sessions/{sid}/chat` (body `ChatIn{message: str, min_length=1}`): 404 without a dataset; `409 {"error": "A reply is already streaming"}` if `chat_lock` is held (acquire non-blocking; release when the generator finishes). Appends the user message to `session.messages`. Input `{"messages": [HumanMessage(message)], "dco": session.dco}`; config `{"configurable": {"thread_id": session.thread_id}}`. Without an injected factory and with `llm_available()` false: stream `error {"message": "Chat needs a GROQ_API_KEY in your .env file."}` then `done`.

- [ ] **Step 1: Write failing tests** with a scripted factory (tool call to `missingness_report`, then text "Answer one"):
  - Events in order: `tool_start` (name `missingness_report`) → `tool_end` (`status == "done"`, `artifact["type"] == "table"`, `summary` non-empty) → `message_done` (`content == "Answer one"`) → `done`.
  - A second turn whose script yields only text (no tool call) → `message_done` equals the **second** script text, not "Answer one" (stale-answer regression).
  - `session.feed` has one card with `status == "done"`.
  - **Review Focus #5:** app created without a factory, `GROQ_API_KEY` and `EDA_FAKE_LLM` unset (monkeypatch) → events `error` (message mentions `GROQ_API_KEY`) then `done`; HTTP 200.
  - Concurrency: with `chat_lock` already acquired, POST → 409.

- [ ] **Step 2: Run** — `venv/Scripts/python -m pytest tests/api/test_chat.py -q` → FAIL.

- [ ] **Step 3: Implement.**

- [ ] **Step 4: Run** → PASS.

- [ ] **Step 5: Commit** — `git commit -m "feat: streaming chat endpoint with tool events"` (add new files first).

---

### Task 11: Chat approvals and history

**Files:**
- Modify: `api/streaming.py`, `api/routes/chat.py`, `api/schemas.py`
- Test: `tests/api/test_chat_approval.py`

**Interfaces:**
- Produces:
  - With HITL enabled, the mapper does **not** emit `tool_start` when the agent proposes calls. In `finish`, when the graph is paused at `human_approval`, store the pending calls in `session.pending_calls` (`[{call_id, name, args}]`), emit `approval_required {calls}`, then `done`.
  - `POST /api/sessions/{sid}/chat/approval` (body `ApprovalIn{approved: bool}`): `409 {"error": "No tool call is waiting for approval"}` when `pending_calls` is empty. Otherwise it streams `graph.stream(Command(resume=approved), config, ...)` through a mapper that first emits `tool_start` for each pending call and clears `pending_calls`. On rejection, the `ToolMessage`s injected by `human_approval_node` arrive from node `human_approval` (not `tools`); map them to `tool_end` with `status: "rejected"`.
  - `GET /api/sessions/{sid}/chat` → `ChatHistory{messages, feed: list[FeedCard] (newest first), pending_approval: list | None}`.

- [ ] **Step 1: Write failing tests** with HITL on (PATCH settings) and a scripted factory (tool call → text "Approved answer"):
  - POST chat → events `approval_required` (one call named `missingness_report`) then `done`, and **no** `tool_start`; `GET /chat` reports `pending_approval` with that call.
  - Approve → `tool_start`, `tool_end` (`done`), `message_done` "Approved answer", `done`; `GET /chat` reports `pending_approval == None` and one feed card with status `done`.
  - Reject (fresh session, scripted second message "Skipped it") → `tool_start`, `tool_end` (`rejected`), `message_done` "Skipped it", `done`.
  - Approval with nothing pending → 409.

- [ ] **Step 2: Run** — `venv/Scripts/python -m pytest tests/api/test_chat_approval.py -q` → FAIL.

- [ ] **Step 3: Implement.**

- [ ] **Step 4: Run all backend tests** — `venv/Scripts/python -m pytest tests/ -q` → all PASS.

- [ ] **Step 5: Commit** — `git commit -am "feat: chat approvals and history restore"` (add any new test file first).

---

### Task 12: Frontend scaffold, theme, API client

**Files:**
- Create: `web/` via `npm create vite@latest web -- --template react-ts`; then `web/vite.config.ts`, `web/src/index.css`, `web/src/api/{types.ts,client.ts,sse.ts}`, `web/src/api/client.test.ts`, `web/src/api/sse.test.ts`
- Modify: `web/package.json`

**Interfaces:**
- Produces:
  - `types.ts`: TypeScript mirrors of spec §3: `DatasetProfile`, `ColumnProfile`, `Flag`, `TargetStatus`, `TargetCandidate`, `TargetConfirmed`, `ProcessInfo`, `ProcessResult` (`{ type: string; note?: string; [k: string]: unknown }`), `FeedCard` (`status: "running" | "done" | "error" | "rejected"`), `PendingCall`, `ChatHistory`, `Settings`. `RunEvent` = discriminated union on `event`: `process_result | process_error | done`. `ChatEvent` = union on `event`: `token | tool_start | tool_end | approval_required | message_done | error | done`, payload fields exactly as spec §3.4.
  - `client.ts`: `class ApiError extends Error { status: number }` (message = server `error` field); `api` object with `createSession()`, `updateSettings(sid, Partial<Settings>)`, `uploadDataset(sid, file: File)`, `loadSample(sid)`, `getDataset(sid)`, `getCandidates(sid)`, `confirmTarget(sid, column)`, `listProcesses()`, `getResults(sid)`, `getChat(sid)`, `uploadDictionary(sid, file)`, `uploadImage(sid, file)`.
  - `sse.ts`: `streamPost<E extends { event: string }>(url: string, body: unknown, onEvent: (e: E) => void, signal: AbortSignal): Promise<void>` built on `@microsoft/fetch-event-source`. It parses `data` as JSON into `{ event, ...payload }`, throws `ApiError` on non-2xx (no retry: `onerror` rethrows), and rejects with `class StreamDroppedError extends Error` when the connection closes before a `done` event.
  - `vite.config.ts`: proxy `/api` → `http://localhost:8000`; Vitest `environment: "jsdom"`, setup file importing `@testing-library/jest-dom`.
  - `package.json` scripts: `dev` = `concurrently -k -n api,web "npm:dev:api" "npm:dev:web"`, `dev:api` = `cd .. && python -m uvicorn api.main:app --reload --port 8000`, `dev:web` = `vite`, `build`, `test` = `vitest run`, `e2e` = `playwright test`.
  - Tailwind + shadcn/ui initialised with **dark as the only theme**; CSS variables in `index.css` set to the Global Constraints hex values; Inter and JetBrains Mono loaded via `@fontsource`; utility class `num` = JetBrains Mono, tabular numerals.

- [ ] **Step 1: Scaffold** — create the Vite app, install the stack libraries from the header plus `concurrently`, `@fontsource/inter`, `@fontsource/jetbrains-mono`, `vitest`, `jsdom`, `@testing-library/react`, `@testing-library/jest-dom`. Run `npx shadcn@latest init`.

- [ ] **Step 2: Write failing tests** — `client.test.ts`: a mocked `fetch` returning `404 {"error":"Session not found"}` makes `api.getDataset("x")` reject with an `ApiError` where `status === 404` and `message === "Session not found"`. `sse.test.ts`: a mocked event source delivering `tool_start` then `done` calls `onEvent` twice with `{event: "tool_start", call_id: ...}`; closing without `done` rejects with `StreamDroppedError`.

- [ ] **Step 3: Run** — `cd web && npm test` → FAIL.

- [ ] **Step 4: Implement** `client.ts` and `sse.ts`.

- [ ] **Step 5: Run** → PASS. Also run `npm run build` → succeeds.

- [ ] **Step 6: Commit** — `git add web && git commit -m "feat(web): scaffold Vite React app, dark theme, typed API client"`

---

### Task 13: Session store and app shell

**Files:**
- Create: `web/src/stores/session.ts`, `web/src/stores/session.test.ts`, `web/src/stores/chatReducer.ts` (types and initial state only), `web/src/components/{TopBar,SettingsPopover,EmptyState}.tsx`, `web/src/App.tsx` (replace scaffold)
- Modify: `web/src/main.tsx`

**Interfaces:**
- Consumes: `api`, `streamPost` (Task 12).
- Produces: `useSession` Zustand store with state `{ sid: string | null; generation: number; profile: DatasetProfile | null; processes: ProcessInfo[]; results: Record<string, ProcessResult>; settings: Settings; activeTab: "overview" | "target" | "analyses" | "automl" | "feed"; chat: ChatState; controllers: Set<AbortController> }` and actions:
  - `bootstrap()`: reads `sessionStorage["eda.sid"]`; if present, hydrates via `getDataset`, `getResults` and `getChat` (each 404 is handled: a session-not-found 404 creates a new session; "No dataset loaded" leaves `profile` null). Otherwise it creates a session.
  - `loadDataset(file | "sample")`, `newSession()`, `setTab(tab)`, `updateSettings(partial)`, `track(controller)`.
  - `resetForNewDataset()`: aborts every tracked controller, increments `generation`, clears results/chat/profile.
  - Create `web/src/stores/chatReducer.ts` here with only the `ChatState` type and `initialChatState` export exactly as defined in Task 18's Interfaces; Task 18 adds the `chatReducer` function.
- Layout: when `profile` is null → `EmptyState` (drop zone accepting `.csv,.tsv,.parquet,.json` plus a "Try a sample dataset" button; skeleton while loading). Otherwise → `TopBar` (dataset chip `name · rows · cols · flags`, "Replace dataset", `SettingsPopover` with "Run generated code (sandboxed)" and "Approve each tool call" switches, "New session") over a `react-resizable-panels` horizontal group: chat panel `defaultSize={38}`, canvas panel with shadcn `Tabs` for the five tabs (placeholder content until Tasks 15–18). Errors from `ApiError` surface via `sonner` toasts.

- [ ] **Step 1: Write failing tests** (`session.test.ts`, mocked `api`): `bootstrap` with a stored sid whose `getDataset` rejects 404 "Session not found" calls `createSession` and stores the new sid. **Review Focus #3:** after `track(c)` then `resetForNewDataset()`, `c.signal.aborted === true` and `generation` incremented.

- [ ] **Step 2: Run** — `cd web && npm test` → FAIL.

- [ ] **Step 3: Implement** the store and shell components.

- [ ] **Step 4: Run** → PASS. Manual check: `npm run dev`, click "Try a sample dataset" → top bar shows `churn.csv · 5,000 rows · 14 cols`.

- [ ] **Step 5: Commit** — `git add web && git commit -m "feat(web): session store, empty state, top bar, split layout"`

---

### Task 14: Charts, renderers, ResultCard

**Files:**
- Create: `scripts/dump_fixtures.py`, `web/src/test/fixtures/*.json`, `web/src/charts/{theme.ts,fields.ts,registry.tsx}`, `web/src/charts/renderers/{Heatmap,MultiChart,GroupedHistograms,BoxPlots,NullMatrix,TableResult,AutomlResult,TextResult,JsonResult}.tsx`, `web/src/components/{ResultCard,CardErrorBoundary,DataTable}.tsx`, `web/src/charts/renderers.test.tsx`

**Interfaces:**
- Produces:
  - `scripts/dump_fixtures.py`: profiles `api/sample_data/churn.csv`, confirms target `churned`, runs every `FREE` registry process, and writes `web/src/test/fixtures/<process_name>.json` via `api.encoding.dumps`.
  - `fields.ts`: `safeField(name: string): string` escapes `.`, `[`, `]` and `\` with a backslash for Vega-Lite field access; `capColumns<T>(items: T[], max: number): { shown: T[]; total: number }`.
  - `theme.ts`: `vegaConfig` (transparent background, Global Constraints palette, axis/label font JetBrains Mono, title font Inter, grid colour `#262a35`).
  - `registry.tsx`: `rendererFor(type: string): React.ComponentType<{ result: ProcessResult }>` mapping spec §5.3 (unknown → `JsonResult`).
  - Caps (Review Focus #2): `Heatmap` and `NullMatrix` show at most 40 columns; `MultiChart`, `GroupedHistograms` and `BoxPlots` render at most 24 charts. Each shows "Showing N of M columns" when capped.
  - `MultiChart` histograms use a quantitative x encoding built from `bin_edges` (`x` = left edge, `x2` = right edge).
  - `ResultCard` props: `{ title: string; result: ProcessResult | { error: string }; cost?: "free" | "llm" | "network"; durationMs?: number; badge?: string; highlighted?: boolean; id?: string }`. Header shows title, cost badge and duration (`num`); body is `rendererFor(result.type)` wrapped in `CardErrorBoundary` (fallback: "This result couldn't be displayed." plus a "Copy JSON" button); actions are expand, copy JSON, and download (PNG via vega `view.toImageURL("png")` for charts, CSV for tables). A `note` renders as a muted caption above the body.

- [ ] **Step 1: Dump fixtures** — `venv/Scripts/python scripts/dump_fixtures.py` → one JSON per FREE process in `web/src/test/fixtures/`.

- [ ] **Step 2: Write failing tests** (`renderers.test.tsx`; mock `vega-embed` to capture the spec it receives):
  - Every fixture renders through `ResultCard` without throwing and without the error-boundary fallback text.
  - **Review Focus #1:** a heatmap result with columns `["price.usd", "Survived [y/n]"]` produces a spec whose field references equal `safeField(...)` of each name; `safeField("price.usd") === "price\\.usd"`.
  - **Review Focus #2:** a heatmap with 200 columns renders "Showing 40 of 200 columns".
  - A `multi_chart` histogram spec uses `type: "quantitative"` on x.
  - A renderer that throws shows "This result couldn't be displayed."

- [ ] **Step 3: Run** — `cd web && npm test` → FAIL.

- [ ] **Step 4: Implement.**

- [ ] **Step 5: Run** → PASS.

- [ ] **Step 6: Commit** — `git add scripts/dump_fixtures.py web && git commit -m "feat(web): Vega renderers, result card, fixtures from backend"`

---

### Task 15: Process checklist, Analyses tab, AutoML tab

**Files:**
- Create: `web/src/components/ProcessChecklist.tsx`, `web/src/hooks/useRun.ts`, `web/src/pages/{AnalysesTab,AutomlTab}.tsx`, `web/src/components/ProcessChecklist.test.tsx`

**Interfaces:**
- Produces:
  - `useRun(): { run(names: string[]): Promise<void>; running: Set<string> }`: posts to `/runs` via `streamPost` with a tracked controller and writes each `process_result` into `results`. A `process_error` is stored as `{ error: message }`; events are ignored if `generation` changed.
  - `ProcessChecklist` props: `{ filter: (p: ProcessInfo) => boolean; runLabel?: string }`. Compact rows (display name from snake_case → sentence case, cost badge, description as tooltip). Defaults: `free` checked, `llm` unchecked; unavailable rows are disabled with `unavailable_reason` as the tooltip. A Run button. Below the list, `ResultCard`s for the filtered processes: skeleton cards for names in `running`, real cards in completion order.
  - `AnalysesTab`: a segmented control with "Statistics" (`statistic`), "Visuals" (`visualization`), "Cleaning and features" (`model_suggestion`); filters out `requires_target`.
  - `AutomlTab`: guarded by a confirmed target (otherwise "Confirm a target in the Target tab first."); a "Run AutoML" button runs `["run_automl_suite"]`; the card has badge "Sample-based baseline".

- [ ] **Step 1: Write failing tests** — given processes `[{name: "missingness_report", cost: "free", available: true}, {name: "context_aware_cleaning_plan", cost: "llm", available: true}, {name: "web_context_lookup", cost: "network", available: false, unavailable_reason: "No search provider is configured"}]`: the free one is checked, the llm one unchecked, the network one disabled. Clicking Run calls `streamPost` with `{processes: ["missingness_report"]}`.

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.

- [ ] **Step 5: Commit** — `git commit -m "feat(web): process checklist, analyses and AutoML tabs"` (add files first).

---

### Task 16: Overview tab

**Files:**
- Create: `web/src/pages/OverviewTab.tsx`, `web/src/components/StatTile.tsx`, `web/src/pages/OverviewTab.test.tsx`

**Interfaces:**
- Consumes: `useSession`, `DataTable`, `ResultCard`, `ProcessChecklist` (Task 15).
- Produces: sections per spec §5.2 Overview:
  - Stat tiles: rows, columns, % missing cells (sum of `null_count` / (rows × cols)), flag count.
  - Flags list grouped by severity (critical → danger colour, warning → warning colour, info → muted).
  - 10-row preview table, then the column dictionary table with columns `Column, Type, Nulls, Min, Max, Mean, Std, Distinct, Optimization, Description`.
  - "Domain context": dictionary upload (`.txt,.md`; toast "Mapped context for N columns"), image upload (`.png,.jpg,.jpeg`, rendered only when some process has `cost === "llm"` and `available`), and a `ProcessChecklist` for category `context`.

- [ ] **Step 1: Write failing tests** — render with a store seeded from a profile fixture (build one from the `churn.csv` upload response by adding `scripts/dump_fixtures.py` output `profile.json`): the tiles show `5,000` and `14`; the dictionary table has 14 body rows; a critical flag renders with the danger style class.

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.

- [ ] **Step 5: Commit** — `git commit -m "feat(web): overview tab"` (add files first).

---

### Task 17: Target tab

**Files:**
- Create: `web/src/pages/TargetTab.tsx`, `web/src/pages/TargetTab.test.tsx`

**Interfaces:**
- Consumes: `api.getCandidates`, `api.confirmTarget`, `ProcessChecklist` (Task 15), `ResultCard`, `vegaConfig`.
- Produces:
  - Candidate list (column, `score` as `num`, reasons) where clicking selects a candidate; a "Confirm target" button. A shadcn `Select` lists all columns for picking a non-candidate.
  - After confirmation: a problem-type badge. For classification: a class-balance bar chart from `class_counts`, then `health.flags` (severity-styled) and `health.recommendations` as a list. For regression: min/max/mean/std `StatTile`s from the column profile.
  - Below: a `ProcessChecklist` filtered to `requires_target` processes.

- [ ] **Step 1: Write failing tests** — mocked `confirmTarget` returning `{problem_type: "binary_classification", class_counts: {"0": 4600, "1": 400}, health: {flags: [{code: "sparse_target", severity: "warning", detail: "..."}], recommendations: ["use StratifiedKFold for cross-validation"]}}` → badge text "Binary classification", the recommendation is visible, and the checklist shows only `requires_target` processes.

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.

- [ ] **Step 5: Commit** — `git commit -m "feat(web): target tab with candidates and health audit"` (add files first).

---

### Task 18: Chat pane and Agent feed

**Files:**
- Modify: `web/src/stores/chatReducer.ts` (add `chatReducer`)
- Create: `web/src/stores/chatReducer.test.ts`, `web/src/pages/{ChatPane,AgentFeedTab}.tsx`

**Interfaces:**
- Produces:
  - `ChatState = { messages: { role: "user" | "assistant"; content: string }[]; streamingText: string; feed: FeedCard[] /* newest first */; pendingApproval: PendingCall[] | null; status: "idle" | "streaming" | "awaiting_approval" | "error" | "dropped"; error: string | null; unreadFeed: number; lastUserMessage: string | null }`. `initialChatState: ChatState`. `chatReducer(state: ChatState, event: ChatEvent | { event: "user_message"; content: string } | { event: "dropped" } | { event: "feed_viewed" }): ChatState`.
  - Reducer rules:
    - `user_message` → append, `status = "streaming"`.
    - `token` → append to `streamingText`.
    - `tool_start` → prepend a `running` card and `unreadFeed + 1`.
    - `tool_end` → update the card by `call_id`, or prepend if missing.
    - `approval_required` → `pendingApproval` set, `status = "awaiting_approval"`.
    - `message_done` → push assistant `content`, clear `streamingText`, `status = "idle"`.
    - `error` → `status = "error"`, store the message.
    - `dropped` → `status = "dropped"`.
    - `feed_viewed` → `unreadFeed = 0`.
    - `done` → if still `streaming`, `idle`.
  - `ChatPane`:
    - Message list with assistant content via `react-markdown` + `remark-gfm`; the streaming text renders live.
    - Each `tool_start`/`tool_end` shows an inline chip `name · 0.4s` with a status dot. Clicking a chip calls `setTab("feed")` and sets the highlighted `call_id`.
    - The approval card lists names and JSON args, with "Approve" and "Reject" buttons that call `streamPost` to `/chat/approval`.
    - Empty state shows suggested prompts: "Any data quality issues?", "Summarise this dataset", and, when a target is confirmed, "What drives `<target>`?".
    - `dropped` shows "Connection lost" with a "Retry" button that resends `lastUserMessage`. `error` shows the message.
    - When no process has `cost === "llm" && available` (the frontend's signal that no LLM is configured), a banner above the composer reads "Chat needs a GROQ_API_KEY in your .env file. Set EDA_FAKE_LLM=1 to try a scripted demo." The composer stays enabled; the backend answers with the same error event.
  - `AgentFeedTab`: the `feed` as `ResultCard`s (title = tool name, `durationMs`, status badge, args as `num` text), each with a collapsible "What the model saw" showing `summary`. A `rejected` card shows "Rejected" and no body. Opening the tab dispatches `feed_viewed`; the tab label shows `unreadFeed` when it is greater than 0.

- [ ] **Step 1: Write failing tests** — `ChatPane` rendered with processes where every `llm` process is unavailable shows the GROQ_API_KEY banner. Reducer tests: the sequence `user_message, tool_start(c1), token("Hel"), token("lo"), tool_end(c1, done), message_done("Hello"), done` ends with two messages, one `done` card, `streamingText === ""`, `status === "idle"`, `unreadFeed === 1`. `approval_required` then `done` → `status === "awaiting_approval"`. A `tool_end` with `status: "rejected"` marks the card rejected.

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement** the reducer, then wire `ChatPane`/`AgentFeedTab` into `App.tsx`; `sendMessage` dispatches `user_message`, calls `streamPost` with a tracked controller, and dispatches `dropped` on `StreamDroppedError`.

- [ ] **Step 4: Run** → PASS. Manual check with `EDA_FAKE_LLM=1`: send "hi" → chip `missingness_report`, a feed card appears with the table, and the scripted answer renders.

- [ ] **Step 5: Commit** — `git commit -m "feat(web): streaming chat pane, approvals, agent feed"` (add files first).

---

### Task 19: E2E smoke, static serving check, docs

**Files:**
- Create: `web/playwright.config.ts`, `web/e2e/smoke.spec.ts`
- Modify: `README.md` (Setup/Usage/Project Structure/Tech Stack), `.devcontainer/devcontainer.json`

**Interfaces:**
- `playwright.config.ts`: two `webServer` entries — `cd .. && python -m uvicorn api.main:app --port 8000` with `env: { EDA_FAKE_LLM: "1" }`, and `npm run dev:web` on 5173 — `baseURL: "http://localhost:5173"`.

- [ ] **Step 1: Write the smoke test** — goto `/` → click "Try a sample dataset" → expect text "5,000" → open "Analyses", click Run → expect a card titled "Missingness report" → type "hi" in the chat composer and press Enter → expect a chip containing `missingness_report` and the text "The column with the most missing values" → open "Agent feed" → expect one card.

- [ ] **Step 2: Run** — `cd web && npx playwright install chromium && npm run e2e` → PASS.

- [ ] **Step 3: Verify built mode** — `cd web && npm run build`, then from the repo root `venv/Scripts/python -m uvicorn api.main:app --port 8000`; `curl -s http://localhost:8000/ | grep -c "<div id=\"root\">"` → `1`.

- [ ] **Step 4: Update docs** — README replaces `streamlit run ui/app.py` with: activate venv → `pip install -r requirements.txt` → `cd web && npm install && npm run dev` → open `http://localhost:5173`. Document `EDA_FAKE_LLM=1` as "demo without an API key". Update the project structure tree and tech-stack table (UI: React + Vite; API: FastAPI + SSE). The devcontainer forwards 5173 and 8000; leave the Streamlit command until Task 20.

- [ ] **Step 5: Commit** — `git commit -am "test(web): e2e smoke; docs for new frontend"` (add new files first).

---

### Task 20: Streamlit cut-over

**Files:**
- Delete: `ui/`
- Modify: `requirements.txt` (remove `streamlit`), `.devcontainer/devcontainer.json` (remove Streamlit install/command and port 8501), `README.md` (remove remaining Streamlit mentions)

- [ ] **Step 1: Walk the parity checklist** in spec §9 manually in the running app (with a real `GROQ_API_KEY` for the LLM items) and tick each box in the spec file. Stop and report any failing item instead of deleting `ui/`.

- [ ] **Step 2: Delete and clean** — `git rm -r ui` and the edits listed above. `grep -ri streamlit --include=*.py --include=*.md --include=*.txt --include=*.json .` (excluding `venv/`, `web/node_modules/`) → only the spec/plan docs match.

- [ ] **Step 3: Full verification** — `venv/Scripts/python -m pytest tests/ -q` → all pass; `cd web && npm test && npm run e2e` → all pass.

- [ ] **Step 4: Commit** — `git commit -am "chore: remove Streamlit UI after parity check"`
