import { cleanup, render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import type { DatasetProfile, FeedCard, ProcessInfo } from "@/api/types"

vi.mock("sonner", () => ({ toast: { error: vi.fn() } }))
vi.mock("@/api/sse", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/api/sse")>()),
  streamPost: vi.fn(),
}))
vi.mock("vega-embed", () => ({
  default: vi.fn(async () => ({
    view: { resize: () => ({ runAsync: async () => {} }), container: () => null },
    finalize: vi.fn(),
  })),
}))

import { streamPost } from "@/api/sse"
import { AgentFeedTab } from "@/pages/AgentFeedTab"
import { ChatPane } from "@/pages/ChatPane"
import { initialChatState } from "@/stores/chatReducer"
import { useSession } from "@/stores/session"

const streamPostMock = vi.mocked(streamPost)

const BANNER = "Chat needs a Groq API key: add your own in Settings, or set GROQ_API_KEY on the server. EDA_FAKE_LLM=1 runs a scripted demo."

const info = (name: string, cost: ProcessInfo["cost"], available: boolean): ProcessInfo => ({
  name,
  description: "",
  cost,
  category: "statistic",
  requires_target: false,
  available,
  unavailable_reason: available ? null : "Needs a GROQ_API_KEY",
})

const card = (call_id: string, extra: Partial<FeedCard> = {}): FeedCard => ({
  call_id,
  name: "missingness_report",
  args: { top: 5 },
  status: "done",
  summary: "col=a pct=0.5",
  artifact: { type: "text", data: "Artifact body" },
  duration_ms: 400,
  created_at: 1,
  ...extra,
})

const profileWithTarget = (column: string | null, confirmed: boolean) =>
  ({ target: { column, confirmed_by_user: confirmed, candidates: [], health: null } }) as unknown as DatasetProfile

beforeEach(() => {
  vi.resetAllMocks()
  useSession.setState(useSession.getInitialState(), true)
  useSession.setState({ sid: "s1", processes: [info("missingness_report", "free", true), info("llm_summary", "llm", true)] })
})
afterEach(cleanup)

describe("ChatPane", () => {
  it("shows the GROQ_API_KEY banner when no LLM process is available, and keeps the composer enabled", () => {
    useSession.setState({ processes: [info("missingness_report", "free", true), info("llm_summary", "llm", false)] })
    render(<ChatPane />)

    expect(screen.getByText(BANNER)).toBeInTheDocument()
    expect(screen.getByRole("textbox", { name: "Message" })).toBeEnabled()
  })

  it("hides the banner when an LLM process is available", () => {
    render(<ChatPane />)
    expect(screen.queryByText(BANNER)).not.toBeInTheDocument()
  })

  it("suggests prompts, including a target-aware one once the target is confirmed", async () => {
    useSession.setState({ profile: profileWithTarget("churned", true) })
    streamPostMock.mockResolvedValue()
    const user = userEvent.setup()
    render(<ChatPane />)

    expect(screen.getByRole("button", { name: "Any data quality issues?" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Summarise this dataset" })).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "What drives churned?" }))

    expect(streamPostMock).toHaveBeenCalledWith(
      "/api/sessions/s1/chat",
      { message: "What drives churned?" },
      expect.any(Function),
      expect.any(AbortSignal),
    )
  })

  it("leaves out the target prompt when the target is not confirmed", () => {
    useSession.setState({ profile: profileWithTarget("churned", false) })
    render(<ChatPane />)
    expect(screen.queryByRole("button", { name: "What drives churned?" })).not.toBeInTheDocument()
  })

  it("renders assistant markdown and the live streaming text", () => {
    useSession.setState({
      chat: {
        ...initialChatState,
        status: "streaming",
        messages: [
          { role: "user", content: "hi" },
          { role: "assistant", content: "**Bold** answer" },
          { role: "user", content: "more" },
        ],
        streamingText: "Partial rep",
      },
    })
    render(<ChatPane />)

    expect(screen.getByText("Bold").tagName).toBe("STRONG")
    expect(screen.getByText("Partial rep")).toBeInTheDocument()
  })

  it("blocks sending while a reply streams or an approval waits", async () => {
    useSession.setState({ chat: { ...initialChatState, status: "streaming" } })
    const user = userEvent.setup()
    render(<ChatPane />)

    await user.type(screen.getByRole("textbox", { name: "Message" }), "hi{Enter}")
    expect(screen.getByRole("button", { name: "Send" })).toBeDisabled()
    useSession.setState({ chat: { ...initialChatState, status: "awaiting_approval" } })
    expect(await screen.findByRole("button", { name: "Send" })).toBeDisabled()
    expect(streamPostMock).not.toHaveBeenCalled()
  })

  it("sends the draft on Enter and clears it", async () => {
    streamPostMock.mockResolvedValue()
    const user = userEvent.setup()
    render(<ChatPane />)

    const box = screen.getByRole("textbox", { name: "Message" })
    await user.type(box, "hi{Enter}")

    expect(box).toHaveValue("")
    expect(streamPostMock).toHaveBeenCalledWith("/api/sessions/s1/chat", { message: "hi" }, expect.any(Function), expect.any(AbortSignal))
  })

  it("opens the Agent feed and highlights the card when a chip is clicked", async () => {
    useSession.setState({
      chat: {
        ...initialChatState,
        messages: [
          { role: "user", content: "hi" },
          { role: "assistant", content: "Done", calls: ["c1"] },
        ],
        feed: [card("c1")],
      },
    })
    const user = userEvent.setup()
    render(<ChatPane />)

    await user.click(screen.getByRole("button", { name: /missingness_report · 0\.4s/ }))

    expect(useSession.getState().activeTab).toBe("feed")
    expect(useSession.getState().highlightedCall).toBe("c1")
  })

  it("lists pending calls and approves them through /chat/approval", async () => {
    useSession.setState({
      chat: {
        ...initialChatState,
        status: "awaiting_approval",
        pendingApproval: [{ call_id: "c1", name: "run_python", args: { code: "df.shape" } }],
      },
    })
    streamPostMock.mockResolvedValue()
    const user = userEvent.setup()
    render(<ChatPane />)

    expect(screen.getByText("run_python")).toBeInTheDocument()
    expect(screen.getByText(/"code": "df.shape"/)).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Approve" }))

    expect(streamPostMock).toHaveBeenCalledWith(
      "/api/sessions/s1/chat/approval",
      { approved: true },
      expect.any(Function),
      expect.any(AbortSignal),
    )
  })

  it("offers Retry after a dropped stream, resending the last message", async () => {
    useSession.setState({
      chat: { ...initialChatState, status: "dropped", messages: [{ role: "user", content: "hi" }], lastUserMessage: "hi" },
    })
    streamPostMock.mockResolvedValue()
    const user = userEvent.setup()
    render(<ChatPane />)

    expect(screen.getByText("Connection lost")).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Retry" }))

    expect(streamPostMock).toHaveBeenCalledWith(
      "/api/sessions/s1/chat",
      { message: "hi" },
      expect.any(Function),
      expect.any(AbortSignal),
    )
  })

  it("shows the error message", () => {
    useSession.setState({ chat: { ...initialChatState, status: "error", error: "Rate limited" } })
    render(<ChatPane />)
    expect(screen.getByText("Rate limited")).toBeInTheDocument()
  })
})

describe("AgentFeedTab", () => {
  it("shows each card with duration, status, args and what the model saw", () => {
    useSession.setState({ chat: { ...initialChatState, feed: [card("c1")] } })
    render(<AgentFeedTab />)

    expect(screen.getByRole("heading", { name: "Missingness report" })).toBeInTheDocument()
    expect(screen.getByText("400 ms")).toBeInTheDocument()
    expect(screen.getByText("Done")).toBeInTheDocument()
    expect(screen.getByText("top=5")).toBeInTheDocument()
    expect(screen.getByText("Artifact body")).toBeInTheDocument()
    expect(screen.getByText("What the model saw")).toBeInTheDocument()
    expect(screen.getByText("col=a pct=0.5")).toBeInTheDocument()
  })

  it("shows a rejected card with no body", () => {
    useSession.setState({
      chat: { ...initialChatState, feed: [card("c1", { status: "rejected", artifact: null, summary: "Rejected by user" })] },
    })
    render(<AgentFeedTab />)

    expect(screen.getByText("Rejected")).toBeInTheDocument()
    expect(screen.queryByText("What the model saw")).not.toBeInTheDocument()
    expect(screen.queryByText("Rejected by user")).not.toBeInTheDocument()
  })

  it("marks the feed viewed when opened", () => {
    useSession.setState({ chat: { ...initialChatState, feed: [card("c1")], unreadFeed: 3 } })
    render(<AgentFeedTab />)
    expect(useSession.getState().chat.unreadFeed).toBe(0)
  })

  it("highlights the card picked from a chat chip", () => {
    useSession.setState({ chat: { ...initialChatState, feed: [card("c1"), card("c2")] }, highlightedCall: "c2" })
    const { container } = render(<AgentFeedTab />)
    expect(container.querySelector("#feed-c2")).toHaveClass("ring-1")
    expect(container.querySelector("#feed-c1")).not.toHaveClass("ring-1")
  })

  it("says when the agent has not called a tool yet", () => {
    render(<AgentFeedTab />)
    expect(screen.getByText(/No tool calls yet/)).toBeInTheDocument()
  })
})
