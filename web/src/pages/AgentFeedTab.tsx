/**
 * Agent feed tab (spec §5.2): one card per tool call the chat agent made, newest
 * first, with its arguments, duration and status, and a collapsible "What the model
 * saw" holding the text summary the model actually received (artifacts never reach
 * it). Running and rejected calls have no result, so their cards are header and
 * arguments only. Opening the tab clears the unread count, and while it is open new
 * cards are marked read as they arrive. A card picked from a chat chip is
 * highlighted and scrolled into view.
 */
import { useEffect } from "react"
import type { FeedCard, FeedStatus } from "@/api/types"
import { humanize } from "@/charts/fields"
import { ResultCard, type ResultCardProps } from "@/components/ResultCard"
import { useSession } from "@/stores/session"

const STATUS_LABEL: Record<FeedStatus, string> = {
  running: "Running",
  done: "Done",
  error: "Error",
  rejected: "Rejected",
}

const feedCardId = (callId: string) => `feed-${callId}`

/** `key=value, ...` with non-string values as JSON. */
function formatArgs(args: Record<string, unknown>): string {
  const parts = Object.entries(args).map(([k, v]) => `${k}=${typeof v === "string" ? v : JSON.stringify(v)}`)
  return parts.length ? parts.join(", ") : "No arguments"
}

function summaryText(summary: unknown): string {
  if (summary == null) return ""
  return typeof summary === "string" ? summary : JSON.stringify(summary, null, 2)
}

function resultOf(card: FeedCard): ResultCardProps["result"] {
  if (card.status === "error") return { error: summaryText(card.summary) || "The tool failed" }
  if (card.status === "done") return card.artifact
  return null
}

function FeedItem({ card, highlighted }: { card: FeedCard; highlighted: boolean }) {
  const seen = card.status === "rejected" ? "" : summaryText(card.summary)
  return (
    <ResultCard
      id={feedCardId(card.call_id)}
      title={card.name ? humanize(card.name) : "Tool call"}
      result={resultOf(card)}
      durationMs={card.duration_ms ?? undefined}
      badge={STATUS_LABEL[card.status]}
      highlighted={highlighted}
    >
      <p className="num text-xs break-all whitespace-pre-wrap text-muted-foreground">{formatArgs(card.args)}</p>
      {seen && (
        <details className="mt-2 text-sm">
          <summary className="cursor-pointer text-muted-foreground select-none">What the model saw</summary>
          <pre className="num mt-2 max-h-80 overflow-auto rounded-md bg-muted p-3 text-xs whitespace-pre-wrap">{seen}</pre>
        </details>
      )}
    </ResultCard>
  )
}

export function AgentFeedTab() {
  const feed = useSession((s) => s.chat.feed)
  const unread = useSession((s) => s.chat.unreadFeed)
  const highlighted = useSession((s) => s.highlightedCall)
  const dispatchChat = useSession((s) => s.dispatchChat)

  useEffect(() => {
    if (unread > 0) dispatchChat({ event: "feed_viewed" })
  }, [unread, dispatchChat])

  useEffect(() => {
    if (highlighted) document.getElementById(feedCardId(highlighted))?.scrollIntoView?.({ block: "nearest" })
  }, [highlighted])

  if (feed.length === 0) {
    return <p className="text-sm text-muted-foreground">No tool calls yet. Ask the agent something in the chat.</p>
  }
  return (
    <div className="flex flex-col gap-4">
      {feed.map((card) => (
        <FeedItem key={card.call_id} card={card} highlighted={card.call_id === highlighted} />
      ))}
    </div>
  )
}
