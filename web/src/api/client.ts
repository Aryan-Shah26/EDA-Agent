/**
 * Typed REST client for the backend (spec §3). Every route lives under `/api`
 * (Vite proxies it in dev, FastAPI serves both in production). Failures reject
 * with `ApiError`, whose message is the server's `{"error": ...}` text, so the UI
 * can show it directly (e.g. "Session not found", "A reply is already streaming").
 * Uploads are multipart with the field name `file`; the browser sets the boundary.
 */
import type {
  ChatHistory,
  DatasetProfile,
  DictionaryMapped,
  ImageContext,
  ProcessInfo,
  ProcessResult,
  SessionCreated,
  Settings,
  TargetCandidate,
  TargetConfirmed,
} from "./types";

export class ApiError extends Error {
  status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

/** Build an `ApiError` from a non-2xx response, preferring the body's `error` field. */
export async function errorFromResponse(res: Response): Promise<ApiError> {
  let message = res.statusText || `Request failed (${res.status})`;
  try {
    const body: unknown = await res.json();
    if (body && typeof body === "object" && "error" in body && typeof body.error === "string") {
      message = body.error;
    }
  } catch {
    // Non-JSON body (e.g. a proxy error page): keep the generic message.
  }
  return new ApiError(res.status, message);
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`/api${path}`, init);
  if (!res.ok) throw await errorFromResponse(res);
  return (await res.json()) as T;
}

function json(method: string, body: unknown): RequestInit {
  return { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
}

function upload(file: File): RequestInit {
  const form = new FormData();
  form.append("file", file);
  return { method: "POST", body: form };
}

const session = (sid: string) => `/sessions/${encodeURIComponent(sid)}`;

export const api = {
  createSession: () => request<SessionCreated>("/sessions", { method: "POST" }),
  getSettings: (sid: string) => request<Settings>(`${session(sid)}/settings`),
  updateSettings: (sid: string, settings: Partial<Settings>) =>
    request<Settings>(`${session(sid)}/settings`, json("PATCH", settings)),
  setGroqKey: (sid: string, api_key: string) =>
    request<Settings>(`${session(sid)}/groq-key`, json("PUT", { api_key })),
  clearGroqKey: (sid: string) => request<Settings>(`${session(sid)}/groq-key`, { method: "DELETE" }),

  uploadDataset: (sid: string, file: File) => request<DatasetProfile>(`${session(sid)}/dataset`, upload(file)),
  loadSample: (sid: string) => request<DatasetProfile>(`${session(sid)}/dataset/sample`, { method: "POST" }),
  getDataset: (sid: string) => request<DatasetProfile>(`${session(sid)}/dataset`),

  getCandidates: (sid: string) => request<TargetCandidate[]>(`${session(sid)}/target/candidates`),
  confirmTarget: (sid: string, column: string) =>
    request<TargetConfirmed>(`${session(sid)}/target`, json("PUT", { column })),

  listProcesses: () => request<ProcessInfo[]>("/processes"),
  getResults: (sid: string) => request<Record<string, ProcessResult>>(`${session(sid)}/results`),
  getChat: (sid: string) => request<ChatHistory>(`${session(sid)}/chat`),

  uploadDictionary: (sid: string, file: File) =>
    request<DictionaryMapped>(`${session(sid)}/context/dictionary`, upload(file)),
  uploadImage: (sid: string, file: File) => request<ImageContext>(`${session(sid)}/context/image`, upload(file)),
};
