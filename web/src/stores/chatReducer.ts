/**
 * Chat state and its starting value. The pure `chatReducer(state, event)` that
 * applies SSE events lands here in Task 18; only the shapes live here for now so
 * the session store can own a `chat` slice.
 */
import type { FeedCard, PendingCall } from "@/api/types";

export type ChatStatus = "idle" | "streaming" | "awaiting_approval" | "error" | "dropped";

export interface ChatState {
  messages: { role: "user" | "assistant"; content: string }[];
  streamingText: string;
  /** One card per agent tool call, newest first. */
  feed: FeedCard[];
  pendingApproval: PendingCall[] | null;
  status: ChatStatus;
  error: string | null;
  unreadFeed: number;
  lastUserMessage: string | null;
}

export const initialChatState: ChatState = {
  messages: [],
  streamingText: "",
  feed: [],
  pendingApproval: null,
  status: "idle",
  error: null,
  unreadFeed: 0,
  lastUserMessage: null,
};
