/**
 * The per-session Zustand store (spec §5.5). The server is the source of truth:
 * `bootstrap` reads the sid from `sessionStorage` and rehydrates profile, results
 * and chat from it. A dataset change or new session bumps `generation` and aborts
 * every tracked request/stream so late responses from the old dataset can never
 * land in the new one; async actions here also compare the generation they started
 * under before writing.
 *
 * Chat turns stream through `sendMessage` / `answerApproval`: each event goes through
 * the pure `chatReducer`, a dropped connection becomes `dropped` (never retried
 * automatically, since tool calls are not idempotent) and a refused request (409)
 * becomes the chat's error. A failed approval request re-reads `GET /chat` so a call
 * the server still holds keeps its approval card.
 *
 * A 404 "Session not found" after bootstrap means the server restarted (sessions live
 * in memory): `handleSessionGone` clears the old state, starts a new session and tells
 * the user, for every request that reports errors (spec §3.6).
 */
import { toast } from "sonner";
import { create } from "zustand";
import { ApiError, api } from "@/api/client";
import { StreamDroppedError, streamPost } from "@/api/sse";
import type { ChatEvent, ChatHistory, DatasetProfile, ProcessInfo, ProcessOutcome, Settings, TargetConfirmed } from "@/api/types";
import { type ChatAction, type ChatState, chatReducer, initialChatState } from "./chatReducer";

export type Tab = "overview" | "target" | "analyses" | "automl" | "feed";

const SID_KEY = "eda.sid";
const SESSION_GONE = "Session not found";
const NO_DATASET = "No dataset loaded";
const SERVER_RESTARTED = "The server restarted. Load a dataset to continue.";
const DEFAULT_SETTINGS: Settings = { enable_sandbox: false, enable_hitl: false, custom_groq_key: false };
const AUTOML_PROCESS = "run_automl_suite";

interface SessionState {
  sid: string | null;
  /** Bumped whenever the dataset or session changes; stale async work compares against it. */
  generation: number;
  /** True while bootstrapping or loading a dataset (drives the empty-state skeleton). */
  loading: boolean;
  profile: DatasetProfile | null;
  processes: ProcessInfo[];
  results: Record<string, ProcessOutcome>;
  /** Server-reported run time per process, known only for results produced in this page load. */
  durations: Record<string, number>;
  /** Process names with a run in flight; lives here so it survives tab/segment unmounts. */
  running: Set<string>;
  /** The last target confirmation (problem type, class counts); the profile alone doesn't carry these. */
  targetInfo: TargetConfirmed | null;
  settings: Settings;
  activeTab: Tab;
  chat: ChatState;
  /** The Agent feed card picked from a chat tool chip. */
  highlightedCall: string | null;
  controllers: Set<AbortController>;

  bootstrap: () => Promise<void>;
  loadDataset: (source: File | "sample") => Promise<void>;
  newSession: () => Promise<void>;
  /** Re-read the profile from the server (e.g. after a dictionary changed column descriptions). */
  refreshProfile: () => Promise<void>;
  /**
   * Record a confirmed target and mirror it into `profile.target` so every tab sees it.
   * A different column drops the results that depend on the target (as the server does).
   */
  setTarget: (confirmed: TargetConfirmed) => void;
  setTab: (tab: Tab) => void;
  updateSettings: (partial: Partial<Settings>) => Promise<void>;
  /** Resolves true when the key was accepted; failures are toasted. */
  setGroqKey: (key: string) => Promise<boolean>;
  clearGroqKey: () => Promise<void>;
  /** Register a request/stream controller so a dataset change can abort it. */
  track: (controller: AbortController) => void;
  /** Drop a controller whose request has finished so the set doesn't grow. */
  untrack: (controller: AbortController) => void;
  markRunning: (names: Iterable<string>) => void;
  markDone: (names: Iterable<string>) => void;
  /** Store a result (or error) last in `results` so key order is completion order. */
  recordResult: (name: string, outcome: ProcessOutcome, durationMs?: number) => void;
  resetForNewDataset: () => void;
  dispatchChat: (action: ChatAction) => void;
  /** Start a chat turn; ignored while a reply streams or an approval waits. */
  sendMessage: (message: string) => Promise<void>;
  /** Answer the pending approval card and stream the resumed turn. */
  answerApproval: (approved: boolean) => Promise<void>;
  /** Open the Agent feed with this call's card highlighted. */
  showFeedCard: (callId: string) => void;
  /**
   * If `e` is a 404 "Session not found", reset, start a new session and tell the user;
   * returns whether it did, so the caller skips its own error handling.
   */
  handleSessionGone: (e: unknown) => boolean;
}

const isApiError = (e: unknown, message: string): boolean =>
  e instanceof ApiError && e.status === 404 && e.message === message;

function report(e: unknown): void {
  if (useSession.getState().handleSessionGone(e)) return;
  toast.error(e instanceof Error ? e.message : "Something went wrong");
}

/** Map `GET /chat` onto the reducer's state shape. */
function chatFromHistory(h: ChatHistory): ChatState {
  return {
    ...initialChatState,
    messages: h.messages,
    feed: h.feed,
    pendingApproval: h.pending_approval,
    status: h.pending_approval ? "awaiting_approval" : "idle",
  };
}

/** Resolve to `null` when the session simply has no dataset yet; rethrow anything else. */
async function orNoDataset<T>(p: Promise<T>): Promise<T | null> {
  try {
    return await p;
  } catch (e) {
    if (isApiError(e, NO_DATASET)) return null;
    throw e;
  }
}

let bootstrapping: Promise<void> | null = null;
/** The new session being started after the old one vanished; several requests may notice at once. */
let restarting: Promise<void> | null = null;

export const useSession = create<SessionState>()((set, get) => {
  /** Create a fresh server session and make it current (dataset state already cleared). */
  async function startSession(): Promise<void> {
    const { session_id } = await api.createSession();
    sessionStorage.setItem(SID_KEY, session_id);
    set({ sid: session_id, settings: DEFAULT_SETTINGS });
  }

  async function loadProcesses(): Promise<void> {
    try {
      set({ processes: await api.listProcesses() });
    } catch (e) {
      report(e);
    }
  }

  async function hydrate(sid: string): Promise<void> {
    const [settings, profile] = await Promise.all([api.getSettings(sid), orNoDataset(api.getDataset(sid))]);
    set({ settings });
    if (!profile) {
      set({ profile: null });
      return;
    }
    const [results, history] = await Promise.all([
      orNoDataset(api.getResults(sid)),
      orNoDataset(api.getChat(sid)),
    ]);
    set({
      profile,
      results: results ?? {},
      chat: history ? chatFromHistory(history) : initialChatState,
    });
  }

  /**
   * Stream one chat request into the reducer, dropping everything once the dataset changes.
   * Resolves to the error when the request itself failed (not a drop), else null.
   */
  async function streamChat(path: string, body: unknown): Promise<unknown> {
    const { sid, generation, track, untrack, dispatchChat } = get();
    if (!sid) return null;
    const controller = new AbortController();
    track(controller);
    const stale = () => get().generation !== generation;
    try {
      await streamPost<ChatEvent>(
        `/api/sessions/${encodeURIComponent(sid)}/${path}`,
        body,
        (e) => {
          if (!stale()) dispatchChat(e);
        },
        controller.signal,
      );
    } catch (e) {
      if (stale() || get().handleSessionGone(e)) return null;
      if (e instanceof StreamDroppedError) {
        dispatchChat({ event: "dropped" });
        return null;
      }
      dispatchChat({ event: "error", message: e instanceof Error ? e.message : "The reply failed" });
      return e;
    } finally {
      untrack(controller);
    }
    return null;
  }

  /** After a failed approval request: bring back the approval card if the call is still pending. */
  async function restorePendingApproval(failure: unknown): Promise<void> {
    const { sid, generation } = get();
    if (!sid) return;
    try {
      const restored = chatFromHistory(await api.getChat(sid));
      if (get().generation !== generation || !restored.pendingApproval) return;
      set((s) => ({ chat: { ...s.chat, pendingApproval: restored.pendingApproval, status: restored.status } }));
      // The approval card replaces the inline error, so say what went wrong here.
      toast.error(failure instanceof Error ? failure.message : "The approval failed");
    } catch {
      // Keep the chat error already shown.
    }
  }

  async function run(): Promise<void> {
    set({ loading: true });
    try {
      const stored = sessionStorage.getItem(SID_KEY);
      void loadProcesses();
      if (!stored) {
        await startSession();
        return;
      }
      set({ sid: stored });
      try {
        await hydrate(stored);
      } catch (e) {
        if (!isApiError(e, SESSION_GONE)) throw e;
        get().resetForNewDataset();
        await startSession();
      }
    } catch (e) {
      report(e);
    } finally {
      set({ loading: false });
    }
  }

  return {
    sid: null,
    generation: 0,
    loading: true,
    profile: null,
    processes: [],
    results: {},
    durations: {},
    running: new Set(),
    targetInfo: null,
    settings: DEFAULT_SETTINGS,
    activeTab: "overview",
    chat: initialChatState,
    highlightedCall: null,
    controllers: new Set(),

    // One in-flight bootstrap at a time: React StrictMode runs effects twice in dev,
    // and two concurrent calls would otherwise create two sessions.
    bootstrap: () => (bootstrapping ??= run().finally(() => (bootstrapping = null))),

    async loadDataset(source) {
      const { sid } = get();
      if (!sid) return;
      // `mine` is the generation this call owns; anything else means a new session or
      // dataset superseded it and its result must be dropped.
      let mine = get().generation;
      const superseded = () => get().generation !== mine;
      const resetOwn = () => {
        get().resetForNewDataset();
        mine = get().generation;
      };
      set({ loading: true });
      try {
        const profile = source === "sample" ? await api.loadSample(sid) : await api.uploadDataset(sid, source);
        if (superseded()) return;
        resetOwn();
        set({ profile });
      } catch (e) {
        report(e);
        if (superseded()) return;
        // The server wipes the old dataset before profiling, so a failed upload may have
        // left it empty: re-read it rather than keep showing a dataset that is gone.
        try {
          const current = await orNoDataset(api.getDataset(sid));
          if (superseded()) return;
          if (current) set({ profile: current });
          else resetOwn();
        } catch {
          // Leave the UI as is; the toast above already told the user what failed.
        }
      } finally {
        if (!superseded()) set({ loading: false });
      }
    },

    async newSession() {
      get().resetForNewDataset();
      set({ sid: null, loading: true });
      sessionStorage.removeItem(SID_KEY);
      try {
        await startSession();
      } catch (e) {
        report(e);
      } finally {
        set({ loading: false });
      }
    },

    async refreshProfile() {
      const { sid, generation } = get();
      if (!sid) return;
      try {
        const profile = await api.getDataset(sid);
        if (get().generation === generation) set({ profile });
      } catch (e) {
        report(e);
      }
    },

    setTarget(confirmed) {
      set((s) => {
        const previous = s.profile?.target.confirmed_by_user ? s.profile.target.column : null;
        // A same-column re-confirm (e.g. the quiet one after a reload) keeps every result.
        const stale = new Set(
          previous === confirmed.column
            ? []
            : [AUTOML_PROCESS, ...s.processes.filter((p) => p.requires_target).map((p) => p.name)],
        );
        const keep = <T,>(record: Record<string, T>) =>
          Object.fromEntries(Object.entries(record).filter(([name]) => !stale.has(name)));
        return {
          targetInfo: confirmed,
          results: keep(s.results),
          durations: keep(s.durations),
          profile: s.profile && {
            ...s.profile,
            target: { ...s.profile.target, column: confirmed.column, confirmed_by_user: true, health: confirmed.health },
          },
        };
      });
    },

    setTab: (activeTab) => set({ activeTab }),

    async updateSettings(partial) {
      const { sid } = get();
      if (!sid) return;
      try {
        const settings = await api.updateSettings(sid, partial);
        set({ settings });
      } catch (e) {
        report(e);
      }
    },

    async setGroqKey(key) {
      const { sid } = get();
      if (!sid) return false;
      try {
        set({ settings: await api.setGroqKey(sid, key) });
        return true;
      } catch (e) {
        report(e);
        return false;
      }
    },

    async clearGroqKey() {
      const { sid } = get();
      if (!sid) return;
      try {
        set({ settings: await api.clearGroqKey(sid) });
      } catch (e) {
        report(e);
      }
    },

    track(controller) {
      set((s) => ({ controllers: new Set(s.controllers).add(controller) }));
    },

    untrack(controller) {
      set((s) => {
        const controllers = new Set(s.controllers);
        controllers.delete(controller);
        return { controllers };
      });
    },

    markRunning(names) {
      set((s) => ({ running: new Set([...s.running, ...names]) }));
    },

    markDone(names) {
      set((s) => {
        const running = new Set(s.running);
        for (const n of names) running.delete(n);
        return { running };
      });
    },

    recordResult(name, outcome, durationMs) {
      set((s) => {
        const { [name]: _old, ...results } = s.results;
        const { [name]: _oldMs, ...durations } = s.durations;
        return {
          results: { ...results, [name]: outcome },
          durations: durationMs === undefined ? durations : { ...durations, [name]: durationMs },
        };
      });
    },

    resetForNewDataset() {
      for (const c of get().controllers) c.abort();
      set((s) => ({
        generation: s.generation + 1,
        controllers: new Set(),
        profile: null,
        results: {},
        durations: {},
        running: new Set(),
        targetInfo: null,
        chat: initialChatState,
        highlightedCall: null,
        activeTab: "overview",
      }));
    },

    dispatchChat(action) {
      set((s) => ({ chat: chatReducer(s.chat, action) }));
    },

    async sendMessage(message) {
      const content = message.trim();
      const { status } = get().chat;
      if (!content || status === "streaming" || status === "awaiting_approval") return;
      get().dispatchChat({ event: "user_message", content });
      await streamChat("chat", { message: content });
    },

    async answerApproval(approved) {
      if (get().chat.status !== "awaiting_approval") return;
      get().dispatchChat({ event: "approval_sent" });
      const failure = await streamChat("chat/approval", { approved });
      if (failure) await restorePendingApproval(failure);
    },

    showFeedCard(callId) {
      set({ activeTab: "feed", highlightedCall: callId });
    },

    handleSessionGone(e) {
      if (!isApiError(e, SESSION_GONE)) return false;
      if (!restarting) {
        get().resetForNewDataset();
        // The reset above supersedes an in-flight loadDataset, whose finally then skips
        // clearing `loading`; clear it here or the skeleton never goes away.
        set({ sid: null, loading: false });
        sessionStorage.removeItem(SID_KEY);
        toast.error(SERVER_RESTARTED);
        restarting = startSession()
          .catch((err: unknown) => {
            toast.error(err instanceof Error ? err.message : "Something went wrong");
          })
          .finally(() => (restarting = null));
      }
      return true;
    },
  };
});
