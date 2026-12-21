/**
 * Left pane: the agent chat (spec §5.2).
 *
 * Answers render as GitHub-flavoured Markdown (through the `text` renderer) and the
 * reply in progress renders live from `streamingText`. Each tool call shows as an
 * inline chip (`name · 0.4s` with a status dot) that opens its Agent feed card.
 * With approvals on, the pending calls appear in an approval card. A dropped stream
 * offers a manual Retry only: chat streams are never retried automatically because
 * tool calls are not idempotent. The composer won't send while a reply streams or an
 * approval waits. When no LLM process is available (no GROQ_API_KEY) a banner says
 * so, but the composer stays enabled and the server answers with the same error.
 */
import { type FormEvent, type KeyboardEvent, useEffect, useMemo, useRef, useState } from "react"
import { Loader2Icon, SendIcon, WifiOffIcon } from "lucide-react"
import type { FeedCard, FeedStatus, PendingCall } from "@/api/types"
import { TextResult } from "@/charts/renderers/TextResult"
import { Button } from "@/components/ui/button"
import { cn } from "@/lib/utils"
import type { ChatMessage } from "@/stores/chatReducer"
import { useSession } from "@/stores/session"

const NO_KEY_BANNER = "Chat needs a Groq API key: add your own in Settings, or set GROQ_API_KEY on the server. EDA_FAKE_LLM=1 runs a scripted demo."

const DOT: Record<FeedStatus, string> = {
  running: "bg-warning animate-pulse",
  done: "bg-success",
  error: "bg-destructive",
  rejected: "bg-muted-foreground",
}

function Markdown({ text }: { text: string }) {
  return <TextResult result={{ type: "text", data: text }} />
}

function ToolChip({ card }: { card: FeedCard }) {
  const showFeedCard = useSession((s) => s.showFeedCard)
  const seconds = card.duration_ms == null ? null : `${(card.duration_ms / 1000).toFixed(1)}s`
  return (
    <button
      type="button"
      onClick={() => showFeedCard(card.call_id)}
      title={`${card.status}: open in Agent feed`}
      className="num inline-flex items-center gap-1.5 rounded-full border bg-card px-2 py-0.5 text-xs text-muted-foreground transition-colors hover:border-primary/60 hover:text-foreground"
    >
      <span aria-hidden className={cn("size-1.5 rounded-full", DOT[card.status])} />
      {card.name ?? "tool"}
      {seconds && ` · ${seconds}`}
    </button>
  )
}

function ToolChips({ calls, cards }: { calls: string[] | undefined; cards: Map<string, FeedCard> }) {
  const shown = (calls ?? []).flatMap((id) => cards.get(id) ?? [])
  if (shown.length === 0) return null
  return (
    <div className="mb-1.5 flex flex-wrap gap-1.5">
      {shown.map((card) => (
        <ToolChip key={card.call_id} card={card} />
      ))}
    </div>
  )
}

function Message({ message, cards }: { message: ChatMessage; cards: Map<string, FeedCard> }) {
  if (message.role === "user") {
    return (
      <div className="max-w-[85%] self-end rounded-xl bg-muted px-3 py-2 text-sm whitespace-pre-wrap text-foreground">
        {message.content}
      </div>
    )
  }
  return (
    <div className="text-foreground">
      <ToolChips calls={message.calls} cards={cards} />
      <Markdown text={message.content} />
    </div>
  )
}

function ApprovalCard({ calls }: { calls: PendingCall[] }) {
  const answerApproval = useSession((s) => s.answerApproval)
  return (
    <section aria-label="Approval required" className="rounded-xl border border-warning/40 bg-card p-3">
      <p className="mb-2 text-sm font-medium text-foreground">The agent wants to run:</p>
      <ul className="flex flex-col gap-2">
        {calls.map((c) => (
          <li key={c.call_id}>
            <span className="num text-sm text-foreground">{c.name}</span>
            <pre className="num mt-1 max-h-48 overflow-auto rounded-md bg-muted p-2 text-xs whitespace-pre-wrap">
              {JSON.stringify(c.args, null, 2)}
            </pre>
          </li>
        ))}
      </ul>
      <div className="mt-3 flex gap-2">
        <Button size="sm" onClick={() => void answerApproval(true)}>
          Approve
        </Button>
        <Button size="sm" variant="outline" onClick={() => void answerApproval(false)}>
          Reject
        </Button>
      </div>
    </section>
  )
}

function Suggestions({ onPick }: { onPick: (prompt: string) => void }) {
  const target = useSession((s) => s.profile?.target)
  const prompts = ["Any data quality issues?", "Summarise this dataset"]
  if (target?.column && target.confirmed_by_user) prompts.push(`What drives ${target.column}?`)
  return (
    <div className="flex flex-1 flex-col items-center justify-center gap-3 text-center">
      <p className="text-sm text-muted-foreground">Ask the agent about this dataset</p>
      <div className="flex flex-wrap justify-center gap-2">
        {prompts.map((p) => (
          <Button key={p} size="sm" variant="outline" onClick={() => onPick(p)}>
            {p}
          </Button>
        ))}
      </div>
    </div>
  )
}

export function ChatPane() {
  const chat = useSession((s) => s.chat)
  const noLlm = useSession(
    (s) => !s.settings.custom_groq_key && s.processes.length > 0 && !s.processes.some((p) => p.cost === "llm" && p.available),
  )
  const sendMessage = useSession((s) => s.sendMessage)
  const [draft, setDraft] = useState("")
  const scroller = useRef<HTMLDivElement>(null)

  const cards = useMemo(() => new Map(chat.feed.map((c) => [c.call_id, c])), [chat.feed])
  const busy = chat.status === "streaming" || chat.status === "awaiting_approval"
  const live = chat.status === "streaming" || chat.streamingText !== "" || chat.turnCalls.length > 0
  const empty = chat.messages.length === 0 && !live && chat.status === "idle"

  // Keep the newest content in view as messages and tokens arrive.
  useEffect(() => {
    const el = scroller.current
    if (el) el.scrollTop = el.scrollHeight
  }, [chat.messages.length, chat.streamingText, chat.status, chat.turnCalls.length])

  function send(text: string) {
    if (busy || !text.trim()) return
    setDraft("")
    void sendMessage(text)
  }

  function onSubmit(e: FormEvent) {
    e.preventDefault()
    send(draft)
  }

  function onKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault()
      send(draft)
    }
  }

  return (
    <section aria-label="Chat" className="flex h-full flex-col">
      <div ref={scroller} className="flex min-h-0 flex-1 flex-col gap-4 overflow-y-auto p-4">
        {empty ? (
          <Suggestions onPick={send} />
        ) : (
          chat.messages.map((m, i) => <Message key={i} message={m} cards={cards} />)
        )}
        {live && (
          <div className="text-foreground" aria-live="polite">
            <ToolChips calls={chat.turnCalls} cards={cards} />
            {chat.streamingText ? (
              <Markdown text={chat.streamingText} />
            ) : (
              chat.status === "streaming" && (
                <Loader2Icon aria-label="Thinking" className="size-4 animate-spin text-muted-foreground" />
              )
            )}
          </div>
        )}
        {chat.status === "awaiting_approval" && chat.pendingApproval && <ApprovalCard calls={chat.pendingApproval} />}
        {chat.status === "dropped" && (
          <div role="alert" className="flex items-center gap-2 text-sm text-warning">
            <WifiOffIcon className="size-4" />
            <span>Connection lost</span>
            <Button
              size="xs"
              variant="outline"
              disabled={!chat.lastUserMessage}
              onClick={() => chat.lastUserMessage && send(chat.lastUserMessage)}
            >
              Retry
            </Button>
          </div>
        )}
        {chat.status === "error" && chat.error && (
          <p role="alert" className="text-sm text-destructive">
            {chat.error}
          </p>
        )}
      </div>
      {noLlm && (
        <p className="mx-4 mb-2 rounded-md border border-warning/40 bg-warning/10 px-3 py-2 text-xs text-warning">
          {NO_KEY_BANNER}
        </p>
      )}
      <form onSubmit={onSubmit} className="flex items-end gap-2 border-t p-3">
        <textarea
          aria-label="Message"
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={onKeyDown}
          rows={2}
          placeholder="Ask about this dataset…"
          className="min-h-10 flex-1 resize-none rounded-lg border bg-transparent px-3 py-2 text-sm text-foreground outline-none placeholder:text-muted-foreground focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-ring/50"
        />
        <Button type="submit" size="icon" aria-label="Send" disabled={busy || !draft.trim()}>
          <SendIcon />
        </Button>
      </form>
    </section>
  )
}
