/**
 * POST-capable SSE helper for the run and chat streams (spec §3.4).
 *
 * The server sends named events (`event:` line) with a JSON `data:` body; each is
 * merged into one `{ event, ...payload }` object for the caller. Streams are never
 * retried: `onerror` rethrows, so a failure rejects the promise instead of the
 * library silently reconnecting and replaying a POST. Every stream ends with a
 * `done` event, so a connection that closes without one was cut mid-turn and
 * rejects with `StreamDroppedError` (the UI offers a manual Retry). Aborting via
 * the signal is a deliberate stop and resolves quietly.
 */
import { fetchEventSource } from "@microsoft/fetch-event-source";
import { errorFromResponse } from "./client";

export class StreamDroppedError extends Error {
  constructor(message = "Connection lost before the stream finished") {
    super(message);
    this.name = "StreamDroppedError";
  }
}

export async function streamPost<E extends { event: string }>(
  url: string,
  body: unknown,
  onEvent: (e: E) => void,
  signal: AbortSignal,
): Promise<void> {
  let finished = false;

  await fetchEventSource(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
    // Keep streaming while the tab is in the background instead of closing and reopening.
    openWhenHidden: true,
    async onopen(res) {
      if (!res.ok) throw await errorFromResponse(res);
    },
    onmessage(msg) {
      if (!msg.data) return;
      const payload: unknown = JSON.parse(msg.data);
      const event = { ...(payload as object), event: msg.event } as E;
      if (event.event === "done") finished = true;
      onEvent(event);
    },
    onerror(err) {
      throw err;
    },
  });

  if (!finished && !signal.aborted) throw new StreamDroppedError();
}
