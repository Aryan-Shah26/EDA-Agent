import { describe, expect, it } from "vitest";
import type { ChatEvent } from "@/api/types";
import { type ChatAction, type ChatState, chatReducer, initialChatState } from "./chatReducer";

const run = (events: ChatAction[], from: ChatState = initialChatState): ChatState => events.reduce(chatReducer, from);

const toolStart = (call_id: string, name = "missingness_report"): ChatEvent => ({
  event: "tool_start",
  call_id,
  name,
  args: { limit: 5 },
});

const toolEnd = (call_id: string, status: "done" | "error" | "rejected", name = "missingness_report"): ChatEvent => ({
  event: "tool_end",
  call_id,
  name,
  status,
  summary: "col=a",
  artifact: status === "done" ? { type: "table" } : null,
  duration_ms: 400,
});

describe("chatReducer", () => {
  it("applies a full turn: messages, one done card, idle, one unread", () => {
    const s = run([
      { event: "user_message", content: "hi" },
      toolStart("c1"),
      { event: "token", text: "Hel" },
      { event: "token", text: "lo" },
      toolEnd("c1", "done"),
      { event: "message_done", content: "Hello" },
      { event: "done" },
    ]);

    expect(s.messages.map((m) => [m.role, m.content])).toEqual([
      ["user", "hi"],
      ["assistant", "Hello"],
    ]);
    expect(s.feed).toHaveLength(1);
    expect(s.feed[0]).toMatchObject({ call_id: "c1", status: "done", duration_ms: 400, args: { limit: 5 } });
    expect(s.streamingText).toBe("");
    expect(s.status).toBe("idle");
    expect(s.unreadFeed).toBe(1);
    expect(s.lastUserMessage).toBe("hi");
  });

  it("streams tokens into streamingText", () => {
    const s = run([{ event: "user_message", content: "hi" }, { event: "token", text: "Hel" }, { event: "token", text: "lo" }]);
    expect(s.streamingText).toBe("Hello");
    expect(s.status).toBe("streaming");
  });

  it("keeps awaiting_approval through the closing done", () => {
    const calls = [{ call_id: "c1", name: "run_python", args: { code: "1+1" } }];
    const s = run([
      { event: "user_message", content: "hi" },
      { event: "approval_required", calls },
      { event: "done" },
    ]);

    expect(s.status).toBe("awaiting_approval");
    expect(s.pendingApproval).toEqual(calls);
  });

  it("marks a card rejected", () => {
    const s = run([toolStart("c1"), toolEnd("c1", "rejected")]);
    expect(s.feed).toHaveLength(1);
    expect(s.feed[0].status).toBe("rejected");
    expect(s.feed[0].artifact).toBeNull();
  });

  it("prepends a card for a tool_end with no matching tool_start", () => {
    const s = run([toolStart("c1"), toolEnd("c2", "error", "describe")]);
    expect(s.feed.map((c) => [c.call_id, c.status])).toEqual([
      ["c2", "error"],
      ["c1", "running"],
    ]);
    expect(s.unreadFeed).toBe(2);
  });

  it("replaces a card whose call_id is reused instead of duplicating it", () => {
    const s = run([toolStart("c1"), toolEnd("c1", "done"), { event: "user_message", content: "again" }, toolStart("c1")]);
    expect(s.feed).toHaveLength(1);
    expect(s.feed[0].status).toBe("running");
    expect(s.turnCalls).toEqual(["c1"]);
  });

  it("keeps the feed newest first", () => {
    const s = run([toolStart("c1"), toolStart("c2")]);
    expect(s.feed.map((c) => c.call_id)).toEqual(["c2", "c1"]);
  });

  it("attaches the turn's calls to the assistant message", () => {
    const s = run([
      { event: "user_message", content: "hi" },
      toolStart("c1"),
      toolStart("c2"),
      { event: "message_done", content: "Hello" },
      { event: "user_message", content: "again" },
    ]);
    expect(s.messages[1].calls).toEqual(["c1", "c2"]);
    expect(s.turnCalls).toEqual([]);
  });

  it("clears the pending approval when the answer is sent", () => {
    const s = run([
      { event: "user_message", content: "hi" },
      { event: "approval_required", calls: [{ call_id: "c1", name: "run_python", args: {} }] },
      { event: "done" },
      { event: "approval_sent" },
    ]);
    expect(s.pendingApproval).toBeNull();
    expect(s.status).toBe("streaming");
  });

  it("stores an error and keeps it through done", () => {
    const s = run([
      { event: "user_message", content: "hi" },
      { event: "error", message: "Chat needs a GROQ_API_KEY in your .env file." },
      { event: "done" },
    ]);
    expect(s.status).toBe("error");
    expect(s.error).toBe("Chat needs a GROQ_API_KEY in your .env file.");
  });

  it("marks a dropped stream and resets the error on the next message", () => {
    const dropped = run([{ event: "user_message", content: "hi" }, { event: "dropped" }]);
    expect(dropped.status).toBe("dropped");

    const retried = run([{ event: "error", message: "x" }, { event: "user_message", content: "hi" }], dropped);
    expect(retried.status).toBe("streaming");
    expect(retried.error).toBeNull();
  });

  it("feed_viewed zeroes the unread count", () => {
    const s = run([toolStart("c1"), toolStart("c2"), { event: "feed_viewed" }]);
    expect(s.unreadFeed).toBe(0);
  });

  it("does not mutate the previous state", () => {
    const before = run([toolStart("c1")]);
    const snapshot = structuredClone(before);
    run([toolEnd("c1", "done"), { event: "message_done", content: "x" }], before);
    expect(before).toEqual(snapshot);
  });
});
