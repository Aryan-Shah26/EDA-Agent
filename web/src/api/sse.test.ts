import { beforeEach, describe, expect, it, vi } from "vitest";
import { fetchEventSource, type EventSourceMessage, type FetchEventSourceInit } from "@microsoft/fetch-event-source";
import { ApiError } from "./client";
import { StreamDroppedError, streamPost } from "./sse";
import type { ChatEvent } from "./types";

vi.mock("@microsoft/fetch-event-source", () => ({ fetchEventSource: vi.fn() }));

const mockedSource = vi.mocked(fetchEventSource);

/** Fake `fetchEventSource`: opens with `response`, delivers `messages`, then closes. */
function fakeStream(messages: Partial<EventSourceMessage>[], response = new Response(null, { status: 200 })) {
  mockedSource.mockImplementation(async (_url, init) => {
    try {
      await init.onopen?.(response);
      for (const m of messages) init.onmessage?.({ id: "", event: "", data: "", ...m });
      init.onclose?.();
    } catch (err) {
      // The real library routes failures through `onerror`; rethrowing there rejects the promise.
      init.onerror?.(err);
    }
  });
}

const sse = (event: string, payload: unknown): Partial<EventSourceMessage> => ({
  event,
  data: JSON.stringify(payload),
});

// Braces matter: vitest would run a returned function (the mock) as a cleanup hook.
beforeEach(() => {
  mockedSource.mockReset();
});

describe("streamPost", () => {
  it("merges the event name into each JSON payload", async () => {
    fakeStream([sse("tool_start", { call_id: "c1", name: "describe", args: {} }), sse("done", {})]);
    const events: ChatEvent[] = [];

    await streamPost<ChatEvent>("/api/x", { message: "hi" }, (e) => events.push(e), new AbortController().signal);

    expect(events).toEqual([
      { event: "tool_start", call_id: "c1", name: "describe", args: {} },
      { event: "done" },
    ]);
  });

  it("rejects with StreamDroppedError when the connection closes before `done`", async () => {
    fakeStream([sse("token", { text: "par" })]);
    const events: ChatEvent[] = [];

    const err = await streamPost<ChatEvent>("/api/x", {}, (e) => events.push(e), new AbortController().signal).catch(
      (e: unknown) => e,
    );

    expect(err).toBeInstanceOf(StreamDroppedError);
    expect(events).toEqual([{ event: "token", text: "par" }]);
  });

  it("throws an ApiError with the server's message on a non-2xx response", async () => {
    fakeStream([], new Response(JSON.stringify({ error: "A reply is already streaming" }), { status: 409 }));

    const err = await streamPost<ChatEvent>("/api/x", {}, () => {}, new AbortController().signal).catch(
      (e: unknown) => e,
    );

    expect(err).toBeInstanceOf(ApiError);
    expect((err as ApiError).status).toBe(409);
    expect((err as ApiError).message).toBe("A reply is already streaming");
  });

  it("posts JSON, keeps the stream open in background tabs and never retries", async () => {
    fakeStream([sse("done", {})]);
    const signal = new AbortController().signal;

    await streamPost<ChatEvent>("/api/x", { message: "hi" }, () => {}, signal);

    const [url, init] = mockedSource.mock.calls[0] as [string, FetchEventSourceInit];
    expect(url).toBe("/api/x");
    expect(init.method).toBe("POST");
    expect(init.body).toBe(JSON.stringify({ message: "hi" }));
    expect(init.openWhenHidden).toBe(true);
    expect(init.signal).toBe(signal);
    expect(() => init.onerror?.(new Error("boom"))).toThrow("boom");
  });

  it("resolves quietly when the caller aborts mid-stream", async () => {
    const controller = new AbortController();
    mockedSource.mockImplementation(async (_url, init) => {
      await init.onopen?.(new Response(null, { status: 200 }));
      controller.abort();
    });

    await expect(streamPost<ChatEvent>("/api/x", {}, () => {}, controller.signal)).resolves.toBeUndefined();
  });
});
