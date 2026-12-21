import { beforeEach, describe, expect, it, vi } from "vitest";
import type { ChatEvent, DatasetProfile, ProcessInfo, TargetConfirmed } from "@/api/types";

vi.mock("sonner", () => ({ toast: { error: vi.fn() } }));
vi.mock("@/api/sse", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/api/sse")>()),
  streamPost: vi.fn(),
}));
vi.mock("@/api/client", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/api/client")>();
  return {
    ...actual,
    api: {
      createSession: vi.fn(),
      getSettings: vi.fn(),
      updateSettings: vi.fn(),
      uploadDataset: vi.fn(),
      loadSample: vi.fn(),
      getDataset: vi.fn(),
      getResults: vi.fn(),
      getChat: vi.fn(),
      listProcesses: vi.fn(),
    },
  };
});

import { toast } from "sonner";
import { ApiError, api } from "@/api/client";
import { StreamDroppedError, streamPost } from "@/api/sse";
import { useSession } from "./session";

const mocked = vi.mocked(api);
const streamPostMock = vi.mocked(streamPost);

const profile = { source_name: "churn.csv", n_rows: 5000, n_cols: 14, flags: [] } as unknown as DatasetProfile;

beforeEach(() => {
  vi.resetAllMocks();
  sessionStorage.clear();
  useSession.setState(useSession.getInitialState(), true);
  mocked.listProcesses.mockResolvedValue([]);
  mocked.getSettings.mockResolvedValue({ enable_sandbox: false, enable_hitl: false, custom_groq_key: false });
});

describe("bootstrap", () => {
  it("creates a session when none is stored", async () => {
    mocked.createSession.mockResolvedValue({ session_id: "s-new" });

    await useSession.getState().bootstrap();

    expect(useSession.getState().sid).toBe("s-new");
    expect(sessionStorage.getItem("eda.sid")).toBe("s-new");
    expect(useSession.getState().loading).toBe(false);
  });

  it("starts a new session when the stored one is gone (404 Session not found)", async () => {
    sessionStorage.setItem("eda.sid", "s-old");
    mocked.getDataset.mockRejectedValue(new ApiError(404, "Session not found"));
    mocked.createSession.mockResolvedValue({ session_id: "s-new" });

    await useSession.getState().bootstrap();

    expect(mocked.createSession).toHaveBeenCalledTimes(1);
    expect(useSession.getState().sid).toBe("s-new");
    expect(sessionStorage.getItem("eda.sid")).toBe("s-new");
    expect(useSession.getState().profile).toBeNull();
  });

  it("keeps the session and leaves profile null on 404 No dataset loaded", async () => {
    sessionStorage.setItem("eda.sid", "s-old");
    mocked.getDataset.mockRejectedValue(new ApiError(404, "No dataset loaded"));

    await useSession.getState().bootstrap();

    expect(mocked.createSession).not.toHaveBeenCalled();
    expect(useSession.getState().sid).toBe("s-old");
    expect(useSession.getState().profile).toBeNull();
  });

  it("hydrates profile, results and chat from the server", async () => {
    sessionStorage.setItem("eda.sid", "s-old");
    mocked.getDataset.mockResolvedValue(profile);
    mocked.getResults.mockResolvedValue({ describe: { type: "table" } });
    mocked.getChat.mockResolvedValue({
      messages: [{ role: "user", content: "hi" }],
      feed: [],
      pending_approval: [{ call_id: "c1", name: "run_python", args: {} }],
    });

    await useSession.getState().bootstrap();

    const s = useSession.getState();
    expect(s.profile).toBe(profile);
    expect(s.results).toEqual({ describe: { type: "table" } });
    expect(s.chat.messages).toEqual([{ role: "user", content: "hi" }]);
    expect(s.chat.pendingApproval).toHaveLength(1);
    expect(s.chat.status).toBe("awaiting_approval");
  });

  it("hydrates settings from the server so the switches match what it enforces", async () => {
    sessionStorage.setItem("eda.sid", "s-old");
    mocked.getSettings.mockResolvedValue({ enable_sandbox: false, enable_hitl: true, custom_groq_key: false });
    mocked.getDataset.mockRejectedValue(new ApiError(404, "No dataset loaded"));

    await useSession.getState().bootstrap();

    expect(mocked.getSettings).toHaveBeenCalledWith("s-old");
    expect(useSession.getState().settings).toEqual({ enable_sandbox: false, enable_hitl: true, custom_groq_key: false });
  });

  it("starts a new session when the settings read reports Session not found", async () => {
    sessionStorage.setItem("eda.sid", "s-old");
    mocked.getSettings.mockRejectedValue(new ApiError(404, "Session not found"));
    mocked.getDataset.mockRejectedValue(new ApiError(404, "No dataset loaded"));
    mocked.createSession.mockResolvedValue({ session_id: "s-new" });

    await useSession.getState().bootstrap();

    expect(useSession.getState().sid).toBe("s-new");
  });

  it("creates only one session when called twice concurrently (StrictMode)", async () => {
    mocked.createSession.mockResolvedValue({ session_id: "s-new" });

    await Promise.all([useSession.getState().bootstrap(), useSession.getState().bootstrap()]);

    expect(mocked.createSession).toHaveBeenCalledTimes(1);
  });

  it("toasts other API errors", async () => {
    sessionStorage.setItem("eda.sid", "s-old");
    mocked.getDataset.mockRejectedValue(new ApiError(500, "Internal error"));

    await useSession.getState().bootstrap();

    expect(toast.error).toHaveBeenCalledWith("Internal error");
    expect(useSession.getState().loading).toBe(false);
  });
});

describe("resetForNewDataset", () => {
  it("aborts tracked controllers and bumps the generation", () => {
    const c = new AbortController();
    const before = useSession.getState().generation;
    useSession.getState().track(c);

    useSession.getState().resetForNewDataset();

    expect(c.signal.aborted).toBe(true);
    expect(useSession.getState().generation).toBe(before + 1);
    expect(useSession.getState().controllers.size).toBe(0);
  });

  it("untrack removes a finished controller so it is no longer aborted", () => {
    const c = new AbortController();
    useSession.getState().track(c);

    useSession.getState().untrack(c);
    useSession.getState().resetForNewDataset();

    expect(c.signal.aborted).toBe(false);
  });

  it("clears profile, results and chat", () => {
    useSession.setState({ profile, results: { a: { type: "t" } } });

    useSession.getState().resetForNewDataset();

    const s = useSession.getState();
    expect(s.profile).toBeNull();
    expect(s.results).toEqual({});
    expect(s.chat.messages).toEqual([]);
  });

  it("forgets the confirmed target's details", () => {
    useSession.setState({ targetInfo: { column: "churned" } as TargetConfirmed });

    useSession.getState().resetForNewDataset();

    expect(useSession.getState().targetInfo).toBeNull();
  });
});

describe("loadDataset", () => {
  beforeEach(() => useSession.setState({ sid: "s1", loading: false }));

  it("loads the sample, resetting state from the previous dataset", async () => {
    const c = new AbortController();
    useSession.getState().track(c);
    mocked.loadSample.mockResolvedValue(profile);

    await useSession.getState().loadDataset("sample");

    expect(mocked.loadSample).toHaveBeenCalledWith("s1");
    expect(useSession.getState().profile).toBe(profile);
    expect(useSession.getState().loading).toBe(false);
    expect(c.signal.aborted).toBe(true);
  });

  it("uploads a file", async () => {
    const file = new File(["a,b"], "x.csv");
    mocked.uploadDataset.mockResolvedValue(profile);

    await useSession.getState().loadDataset(file);

    expect(mocked.uploadDataset).toHaveBeenCalledWith("s1", file);
    expect(useSession.getState().profile).toBe(profile);
  });

  it("toasts the server error and resyncs when the upload fails", async () => {
    useSession.setState({ profile });
    mocked.uploadDataset.mockRejectedValue(new ApiError(422, "Could not read this file"));
    mocked.getDataset.mockRejectedValue(new ApiError(404, "No dataset loaded"));

    await useSession.getState().loadDataset(new File(["x"], "bad.csv"));

    expect(toast.error).toHaveBeenCalledWith("Could not read this file");
    expect(useSession.getState().profile).toBeNull();
    expect(useSession.getState().loading).toBe(false);
  });

  it("keeps the current dataset when a failed upload left the server's dataset intact", async () => {
    useSession.setState({ profile });
    mocked.uploadDataset.mockRejectedValue(new ApiError(422, "Unsupported file type '.txt'"));
    mocked.getDataset.mockResolvedValue(profile);

    await useSession.getState().loadDataset(new File(["x"], "bad.txt"));

    expect(useSession.getState().profile).toBe(profile);
  });

  it("drops a result that arrives after a new session replaced this one", async () => {
    let resolve!: (p: DatasetProfile) => void;
    mocked.loadSample.mockReturnValue(new Promise((r) => (resolve = r)));
    mocked.createSession.mockResolvedValue({ session_id: "s2" });

    const pending = useSession.getState().loadDataset("sample");
    await useSession.getState().newSession();
    resolve(profile);
    await pending;

    expect(useSession.getState().sid).toBe("s2");
    expect(useSession.getState().profile).toBeNull();
  });
});

describe("newSession", () => {
  it("aborts in-flight work and swaps the stored sid", async () => {
    const c = new AbortController();
    useSession.setState({ sid: "s1", profile });
    useSession.getState().track(c);
    mocked.createSession.mockResolvedValue({ session_id: "s2" });

    await useSession.getState().newSession();

    expect(c.signal.aborted).toBe(true);
    expect(useSession.getState().sid).toBe("s2");
    expect(useSession.getState().profile).toBeNull();
    expect(sessionStorage.getItem("eda.sid")).toBe("s2");
  });
});

describe("updateSettings", () => {
  it("stores the settings the server echoes back", async () => {
    useSession.setState({ sid: "s1" });
    mocked.updateSettings.mockResolvedValue({ enable_sandbox: true, enable_hitl: false, custom_groq_key: false });

    await useSession.getState().updateSettings({ enable_sandbox: true });

    expect(mocked.updateSettings).toHaveBeenCalledWith("s1", { enable_sandbox: true });
    expect(useSession.getState().settings).toEqual({ enable_sandbox: true, enable_hitl: false, custom_groq_key: false });
  });

  it("toasts and keeps the old settings on failure", async () => {
    useSession.setState({ sid: "s1" });
    mocked.updateSettings.mockRejectedValue(new ApiError(409, "A reply is already streaming"));

    await useSession.getState().updateSettings({ enable_hitl: true });

    expect(toast.error).toHaveBeenCalledWith("A reply is already streaming");
    expect(useSession.getState().settings.enable_hitl).toBe(false);
  });
});

describe("refreshProfile", () => {
  it("replaces the profile with the server's current one", async () => {
    useSession.setState({ sid: "s1", profile });
    const fresh = { ...profile, n_rows: 6000 } as DatasetProfile;
    mocked.getDataset.mockResolvedValue(fresh);

    await useSession.getState().refreshProfile();

    expect(mocked.getDataset).toHaveBeenCalledWith("s1");
    expect(useSession.getState().profile).toBe(fresh);
  });

  it("drops a profile that arrives after the dataset changed", async () => {
    useSession.setState({ sid: "s1", profile });
    let resolve: (p: DatasetProfile) => void = () => {};
    mocked.getDataset.mockReturnValue(new Promise((r) => (resolve = r)));

    const pending = useSession.getState().refreshProfile();
    useSession.getState().resetForNewDataset();
    resolve({ ...profile, n_rows: 1 } as DatasetProfile);
    await pending;

    expect(useSession.getState().profile).toBeNull();
  });

  it("toasts and keeps the profile when the refresh fails", async () => {
    useSession.setState({ sid: "s1", profile });
    mocked.getDataset.mockRejectedValue(new Error("boom"));

    await useSession.getState().refreshProfile();

    expect(toast.error).toHaveBeenCalledWith("boom");
    expect(useSession.getState().profile).toBe(profile);
  });
});

describe("handleSessionGone", () => {
  it("ignores other errors", () => {
    expect(useSession.getState().handleSessionGone(new ApiError(404, "No dataset loaded"))).toBe(false);
    expect(useSession.getState().handleSessionGone(new Error("boom"))).toBe(false);
    expect(mocked.createSession).not.toHaveBeenCalled();
  });

  it("starts one new session when several requests notice at once", async () => {
    useSession.setState({ sid: "s-old", profile });
    mocked.createSession.mockResolvedValue({ session_id: "s-new" });
    const gone = new ApiError(404, "Session not found");

    expect(useSession.getState().handleSessionGone(gone)).toBe(true);
    expect(useSession.getState().handleSessionGone(gone)).toBe(true);

    await vi.waitFor(() => expect(useSession.getState().sid).toBe("s-new"));
    expect(mocked.createSession).toHaveBeenCalledTimes(1);
    expect(toast.error).toHaveBeenCalledTimes(1);
  });

  it("a 404 during loadDataset starts a new session and clears loading", async () => {
    useSession.setState({ sid: "s-old", loading: false });
    mocked.uploadDataset.mockRejectedValue(new ApiError(404, "Session not found"));
    mocked.createSession.mockResolvedValue({ session_id: "s-new" });

    await useSession.getState().loadDataset(new File(["a,b\n1,2"], "d.csv"));

    await vi.waitFor(() => expect(useSession.getState().sid).toBe("s-new"));
    expect(useSession.getState().loading).toBe(false);
  });

  it("is used by other requests' error reports (refreshProfile)", async () => {
    useSession.setState({ sid: "s-old", profile });
    mocked.getDataset.mockRejectedValue(new ApiError(404, "Session not found"));
    mocked.createSession.mockResolvedValue({ session_id: "s-new" });

    await useSession.getState().refreshProfile();

    await vi.waitFor(() => expect(useSession.getState().sid).toBe("s-new"));
    expect(useSession.getState().profile).toBeNull();
    expect(toast.error).toHaveBeenCalledWith("The server restarted. Load a dataset to continue.");
  });
});

describe("setTab", () => {
  it("switches the active tab", () => {
    useSession.getState().setTab("feed");
    expect(useSession.getState().activeTab).toBe("feed");
  });
});

describe("setTarget", () => {
  const confirmed: TargetConfirmed = {
    column: "churned",
    problem_type: "binary_classification",
    class_counts: { "0": 4600, "1": 400 },
    health: { column: "churned", null_pct: 0, distinct_count: 2, flags: [], recommendations: [] },
  };
  const withTarget = {
    ...profile,
    target: { column: null, confirmed_by_user: false, candidates: [], health: null },
  } as unknown as DatasetProfile;

  it("keeps the confirmation and syncs profile.target so other tabs see it", () => {
    useSession.setState({ profile: withTarget });

    useSession.getState().setTarget(confirmed);

    const s = useSession.getState();
    expect(s.targetInfo).toBe(confirmed);
    expect(s.profile?.target).toMatchObject({ column: "churned", confirmed_by_user: true, health: confirmed.health });
  });

  it("drops target-dependent results when the column changes", () => {
    useSession.setState({
      profile: { ...withTarget, target: { ...withTarget.target, column: "plan", confirmed_by_user: true } },
      processes: [
        { name: "missingness_report", requires_target: false },
        { name: "target_correlation_rank", requires_target: true },
      ] as ProcessInfo[],
      results: { missingness_report: { type: "table" }, target_correlation_rank: { type: "table" }, run_automl_suite: { type: "automl" } },
      durations: { missingness_report: 5, target_correlation_rank: 7, run_automl_suite: 9 },
    });

    useSession.getState().setTarget(confirmed);

    expect(Object.keys(useSession.getState().results)).toEqual(["missingness_report"]);
    expect(useSession.getState().durations).toEqual({ missingness_report: 5 });
  });

  it("keeps every result on a same-column re-confirm", () => {
    const results = { target_correlation_rank: { type: "table" }, run_automl_suite: { type: "automl" } };
    useSession.setState({
      profile: { ...withTarget, target: { ...withTarget.target, column: "churned", confirmed_by_user: true } },
      processes: [{ name: "target_correlation_rank", requires_target: true }] as ProcessInfo[],
      results,
    });

    useSession.getState().setTarget(confirmed);

    expect(useSession.getState().results).toEqual(results);
  });

  it("is a no-op for the profile when none is loaded", () => {
    useSession.getState().setTarget(confirmed);

    expect(useSession.getState().profile).toBeNull();
  });
});

describe("chat actions", () => {
  beforeEach(() => useSession.setState({ sid: "s1" }));

  /** Make the next stream emit `events`, then settle with `end` (resolve, or reject with it). */
  function streamWith(events: ChatEvent[], end?: Error) {
    streamPostMock.mockImplementationOnce(async (_url, _body, onEvent, signal) => {
      expect(useSession.getState().controllers.has(controllerOf(signal))).toBe(true);
      for (const e of events) onEvent(e);
      if (end) throw end;
    });
  }
  const controllerOf = (signal: AbortSignal) => [...useSession.getState().controllers].find((c) => c.signal === signal)!;

  it("sendMessage appends the user message and applies the streamed events", async () => {
    streamWith([
      { event: "token", text: "Hi" },
      { event: "message_done", content: "Hi there" },
      { event: "done" },
    ]);

    await useSession.getState().sendMessage("hello");

    expect(streamPostMock).toHaveBeenCalledWith(
      "/api/sessions/s1/chat",
      { message: "hello" },
      expect.any(Function),
      expect.any(AbortSignal),
    );
    const { chat, controllers } = useSession.getState();
    expect(chat.messages.map((m) => m.content)).toEqual(["hello", "Hi there"]);
    expect(chat.status).toBe("idle");
    expect(controllers.size).toBe(0);
  });

  it("dispatches dropped when the stream closes early", async () => {
    streamWith([{ event: "token", text: "Hi" }], new StreamDroppedError());

    await useSession.getState().sendMessage("hello");

    expect(useSession.getState().chat.status).toBe("dropped");
    expect(useSession.getState().chat.lastUserMessage).toBe("hello");
  });

  it("surfaces a refused request (409) as the chat error", async () => {
    streamWith([], new ApiError(409, "A reply is already streaming"));

    await useSession.getState().sendMessage("hello");

    expect(useSession.getState().chat.status).toBe("error");
    expect(useSession.getState().chat.error).toBe("A reply is already streaming");
  });

  it("does not send while a reply streams or an approval waits", async () => {
    for (const status of ["streaming", "awaiting_approval"] as const) {
      useSession.setState((s) => ({ chat: { ...s.chat, status } }));
      await useSession.getState().sendMessage("hello");
    }
    await useSession.getState().sendMessage("   ");
    expect(streamPostMock).not.toHaveBeenCalled();
  });

  it("ignores events and errors that arrive after the dataset changed", async () => {
    streamPostMock.mockImplementationOnce(async (_url, _body, onEvent) => {
      useSession.getState().resetForNewDataset();
      const late: ChatEvent = { event: "token", text: "late" };
      onEvent(late);
      throw new StreamDroppedError();
    });

    await useSession.getState().sendMessage("hello");

    expect(useSession.getState().chat).toEqual(useSession.getInitialState().chat);
  });

  it("answerApproval clears the pending calls and streams the resumed turn", async () => {
    useSession.setState((s) => ({
      chat: { ...s.chat, status: "awaiting_approval", pendingApproval: [{ call_id: "c1", name: "run_python", args: {} }] },
    }));
    streamWith([
      { event: "tool_start", call_id: "c1", name: "run_python", args: {} },
      { event: "tool_end", call_id: "c1", name: "run_python", status: "rejected", summary: "", artifact: null, duration_ms: 1 },
      { event: "message_done", content: "Okay" },
      { event: "done" },
    ]);

    await useSession.getState().answerApproval(false);

    expect(streamPostMock).toHaveBeenCalledWith(
      "/api/sessions/s1/chat/approval",
      { approved: false },
      expect.any(Function),
      expect.any(AbortSignal),
    );
    const { chat } = useSession.getState();
    expect(chat.pendingApproval).toBeNull();
    expect(chat.feed[0].status).toBe("rejected");
    expect(chat.status).toBe("idle");
  });

  it("answerApproval restores the approval card when the request fails", async () => {
    const calls = [{ call_id: "c1", name: "run_python", args: {} }];
    useSession.setState((s) => ({ chat: { ...s.chat, status: "awaiting_approval", pendingApproval: calls } }));
    streamWith([], new ApiError(500, "Something went wrong on the server"));
    mocked.getChat.mockResolvedValue({ messages: [], feed: [], pending_approval: calls });

    await useSession.getState().answerApproval(true);

    expect(mocked.getChat).toHaveBeenCalledWith("s1");
    const { chat } = useSession.getState();
    expect(chat.status).toBe("awaiting_approval");
    expect(chat.pendingApproval).toEqual(calls);
    expect(toast.error).toHaveBeenCalledWith("Something went wrong on the server");
  });

  it("answerApproval keeps the error when nothing is pending on the server", async () => {
    useSession.setState((s) => ({
      chat: { ...s.chat, status: "awaiting_approval", pendingApproval: [{ call_id: "c1", name: "run_python", args: {} }] },
    }));
    streamWith([], new ApiError(409, "No tool call is waiting for approval"));
    mocked.getChat.mockResolvedValue({ messages: [], feed: [], pending_approval: null });

    await useSession.getState().answerApproval(true);

    expect(useSession.getState().chat.status).toBe("error");
    expect(useSession.getState().chat.error).toBe("No tool call is waiting for approval");
  });

  it("a dropped approval stream does not re-read the chat", async () => {
    useSession.setState((s) => ({
      chat: { ...s.chat, status: "awaiting_approval", pendingApproval: [{ call_id: "c1", name: "run_python", args: {} }] },
    }));
    streamWith([], new StreamDroppedError());

    await useSession.getState().answerApproval(true);

    expect(mocked.getChat).not.toHaveBeenCalled();
    expect(useSession.getState().chat.status).toBe("dropped");
  });

  it("a chat that gets 404 Session not found starts a new session", async () => {
    sessionStorage.setItem("eda.sid", "s1");
    useSession.setState({ profile });
    streamWith([], new ApiError(404, "Session not found"));
    mocked.createSession.mockResolvedValue({ session_id: "s-new" });

    await useSession.getState().sendMessage("hello");

    await vi.waitFor(() => expect(useSession.getState().sid).toBe("s-new"));
    expect(mocked.createSession).toHaveBeenCalledTimes(1);
    expect(sessionStorage.getItem("eda.sid")).toBe("s-new");
    const s = useSession.getState();
    expect(s.profile).toBeNull();
    expect(s.chat).toEqual(useSession.getInitialState().chat);
    expect(toast.error).toHaveBeenCalledWith("The server restarted. Load a dataset to continue.");
  });

  it("showFeedCard opens the feed tab with the card highlighted", () => {
    useSession.getState().showFeedCard("c7");
    expect(useSession.getState().activeTab).toBe("feed");
    expect(useSession.getState().highlightedCall).toBe("c7");
  });

  it("resetForNewDataset forgets the highlighted card", () => {
    useSession.getState().showFeedCard("c7");
    useSession.getState().resetForNewDataset();
    expect(useSession.getState().highlightedCall).toBeNull();
  });
});
