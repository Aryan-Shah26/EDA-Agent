/**
 * Chat state and the pure `chatReducer(state, event)` that applies chat SSE events
 * (spec §3.4, §5.5) plus a few client-side actions to it.
 *
 * Besides the server's events the reducer takes `user_message` (a turn starts),
 * `approval_sent` (the user answered the approval card and the resumed turn starts
 * streaming), `dropped` (the stream closed before `done`) and `feed_viewed` (the
 * Agent feed tab was opened). Tool calls made during the current turn are collected
 * in `turnCalls` and moved onto the assistant message at `message_done`, so each
 * answer keeps its inline tool chips; a turn spans its approval round trip, since no
 * new user message starts in between. History loaded from `GET /chat` has no such
 * link, so restored answers show no chips (their calls are still in the feed).
 */
import type { ChatEvent, FeedCard, PendingCall } from "@/api/types";

export type ChatStatus = "idle" | "streaming" | "awaiting_approval" | "error" | "dropped";

export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  /** Call ids of the tools an assistant answer used, in call order (live turns only). */
  calls?: string[];
}

export interface ChatState {
  messages: ChatMessage[];
  streamingText: string;
  /** One card per agent tool call, newest first. */
  feed: FeedCard[];
  pendingApproval: PendingCall[] | null;
  status: ChatStatus;
  error: string | null;
  unreadFeed: number;
  lastUserMessage: string | null;
  /** Call ids started in the turn in progress; attached to its answer at `message_done`. */
  turnCalls: string[];
}

export type ChatAction =
  | ChatEvent
  | { event: "user_message"; content: string }
  | { event: "approval_sent" }
  | { event: "dropped" }
  | { event: "feed_viewed" };

export const initialChatState: ChatState = {
  messages: [],
  streamingText: "",
  feed: [],
  pendingApproval: null,
  status: "idle",
  error: null,
  unreadFeed: 0,
  lastUserMessage: null,
  turnCalls: [],
};

/**
 * Add a card at the front of the feed and to the current turn. A card already there
 * with the same `call_id` is replaced, as the server's call_id-keyed feed does, so a
 * reused id (the fake demo model restarts its ids when the graph is rebuilt) never
 * yields duplicate cards.
 */
function addCard(state: ChatState, card: FeedCard): ChatState {
  const others = (ids: string[]) => ids.filter((id) => id !== card.call_id);
  return {
    ...state,
    feed: [card, ...state.feed.filter((c) => c.call_id !== card.call_id)],
    unreadFeed: state.unreadFeed + 1,
    turnCalls: [...others(state.turnCalls), card.call_id],
  };
}

export function chatReducer(state: ChatState, action: ChatAction): ChatState {
  switch (action.event) {
    case "user_message":
      return {
        ...state,
        messages: [...state.messages, { role: "user", content: action.content }],
        streamingText: "",
        status: "streaming",
        error: null,
        lastUserMessage: action.content,
        turnCalls: [],
      };
    case "token":
      return { ...state, streamingText: state.streamingText + action.text };
    case "tool_start":
      return addCard(state, {
        call_id: action.call_id,
        name: action.name,
        args: action.args,
        status: "running",
        summary: null,
        artifact: null,
        duration_ms: null,
        created_at: Date.now() / 1000,
      });
    case "tool_end": {
      const { event: _event, ...end } = action;
      if (!state.feed.some((c) => c.call_id === end.call_id)) {
        return addCard(state, { ...end, args: {}, created_at: Date.now() / 1000 });
      }
      return {
        ...state,
        feed: state.feed.map((c) => (c.call_id === end.call_id ? { ...c, ...end, name: end.name ?? c.name } : c)),
      };
    }
    case "approval_required":
      return { ...state, pendingApproval: action.calls, status: "awaiting_approval" };
    case "approval_sent":
      return { ...state, pendingApproval: null, status: "streaming", error: null };
    case "message_done":
      return {
        ...state,
        messages: [...state.messages, { role: "assistant", content: action.content, calls: state.turnCalls }],
        streamingText: "",
        status: "idle",
        turnCalls: [],
      };
    case "error":
      return { ...state, status: "error", error: action.message };
    case "dropped":
      return { ...state, status: "dropped" };
    case "feed_viewed":
      return { ...state, unreadFeed: 0 };
    case "done":
      return state.status === "streaming" ? { ...state, status: "idle" } : state;
  }
}
