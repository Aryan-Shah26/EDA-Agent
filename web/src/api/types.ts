/**
 * TypeScript mirrors of the backend contract (spec §3), taken from
 * `api/schemas.py` and the route/streaming modules rather than the spec prose.
 * Optional-looking fields are `T | null` where the server always sends the key
 * (Pydantic serialises `None` as `null`), and `?:` only where the key may be absent.
 */

export type Severity = "info" | "warning" | "critical";

export interface ColumnProfile {
  name: string;
  dtype: string;
  null_count: number;
  null_pct: number;
  distinct_count: number | null;
  distinct_is_approx: boolean;
  min_val: unknown;
  max_val: unknown;
  mean: number | null;
  std: number | null;
  skew: number | null;
  description: string;
}

export interface Flag {
  code: string;
  severity: Severity;
  message: string;
  column: string | null;
}

export interface TargetCandidate {
  column: string;
  score: number;
  reasons: string[];
}

export interface TargetHealthFlag {
  code: string;
  severity: Severity;
  detail: string;
}

/** Output of `audit_target_health`; class fields are present for classification targets only. */
export interface TargetHealth {
  column: string;
  null_pct: number;
  distinct_count: number | null;
  flags: TargetHealthFlag[];
  recommendations: string[];
  n_classes?: number;
  minority_ratio?: number;
  entropy?: number;
}

export interface TargetStatus {
  column: string | null;
  confirmed_by_user: boolean;
  candidates: TargetCandidate[];
  health: TargetHealth | null;
}

export interface DatasetProfile {
  source_name: string;
  n_rows: number | null;
  n_cols: number;
  columns: ColumnProfile[];
  flags: Flag[];
  /** First 10 rows of the reservoir sample. */
  preview: Record<string, unknown>[];
  /** Column -> hint ("-" when none applies). */
  optimization_hints: Record<string, string>;
  target: TargetStatus;
}

export type ProblemType =
  | "binary_classification"
  | "multiclass_classification"
  | "regression"
  | "unknown";

export interface TargetConfirmed {
  column: string;
  problem_type: ProblemType;
  health: TargetHealth;
  /** Classification only; keys are stringified labels. */
  class_counts: Record<string, number> | null;
}

export type ProcessCost = "free" | "llm" | "network";

export interface ProcessInfo {
  name: string;
  description: string;
  cost: ProcessCost;
  category: string;
  requires_target: boolean;
  available: boolean;
  unavailable_reason: string | null;
}

/** The existing process result dict; renderers switch on `type`. */
export interface ProcessResult {
  type: string;
  note?: string;
  [k: string]: unknown;
}

/** What the session store holds per process: a result, or the message of a failed run. */
export type ProcessOutcome = ProcessResult | { error: string };

export type FeedStatus = "running" | "done" | "error" | "rejected";

export interface FeedCard {
  call_id: string;
  name: string | null;
  args: Record<string, unknown>;
  status: FeedStatus;
  summary: unknown;
  artifact: ProcessResult | null;
  duration_ms: number | null;
  created_at: number;
}

export interface PendingCall {
  call_id: string;
  name: string;
  args: Record<string, unknown>;
}

export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
}

/** `GET /chat`: what a reload needs to restore the conversation. `feed` is newest first. */
export interface ChatHistory {
  messages: ChatMessage[];
  feed: FeedCard[];
  pending_approval: PendingCall[] | null;
}

export interface Settings {
  enable_sandbox: boolean;
  enable_hitl: boolean;
  /** The session uses the visitor's own Groq key (read-only; the key itself never comes back). */
  custom_groq_key: boolean;
}

export interface SessionCreated {
  session_id: string;
}

export interface DictionaryMapped {
  mapped: Record<string, string>;
}

export interface ImageContext {
  label: string;
  description: string;
}

/** SSE events. The client merges the `event:` name into the JSON payload. */
export type RunEvent =
  | { event: "process_result"; name: string; result: ProcessResult; duration_ms: number }
  | { event: "process_error"; name: string; message: string }
  | { event: "done" };

export type ToolEndStatus = "done" | "error" | "rejected";

export type ChatEvent =
  | { event: "token"; text: string }
  | { event: "tool_start"; call_id: string; name: string; args: Record<string, unknown> }
  | {
      event: "tool_end";
      call_id: string;
      name: string | null;
      status: ToolEndStatus;
      summary: unknown;
      artifact: ProcessResult | null;
      duration_ms: number | null;
    }
  | { event: "approval_required"; calls: PendingCall[] }
  | { event: "message_done"; content: string }
  | { event: "error"; message: string }
  | { event: "done" };
