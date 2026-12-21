import { act, cleanup, render, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import type { ProcessInfo, RunEvent } from "@/api/types"

vi.mock("sonner", () => ({ toast: { error: vi.fn() } }))
vi.mock("@/api/sse", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/api/sse")>()),
  streamPost: vi.fn(),
}))

import { toast } from "sonner"
import { ApiError } from "@/api/client"
import { streamPost } from "@/api/sse"
import { ProcessChecklist } from "@/components/ProcessChecklist"
import { useSession } from "@/stores/session"

const streamPostMock = vi.mocked(streamPost)

const info = (p: Partial<ProcessInfo> & Pick<ProcessInfo, "name" | "cost">): ProcessInfo => ({
  description: `About ${p.name}`,
  category: "statistic",
  requires_target: false,
  available: true,
  unavailable_reason: null,
  ...p,
})

const processes: ProcessInfo[] = [
  info({ name: "missingness_report", cost: "free" }),
  info({ name: "context_aware_cleaning_plan", cost: "llm" }),
  info({
    name: "web_context_lookup",
    cost: "network",
    available: false,
    unavailable_reason: "No search provider is configured",
  }),
]

type Emit = (e: RunEvent) => void

/** Make `streamPost` hand its `onEvent` to the test, finishing when `finish` is called. */
function controlledStream() {
  let emit: Emit = () => {}
  let finish: () => void = () => {}
  streamPostMock.mockImplementation(
    (_url, _body, onEvent) =>
      new Promise<void>((resolve) => {
        emit = onEvent as Emit
        finish = resolve
      }),
  )
  return { emit: (e: RunEvent) => act(() => emit(e)), finish: () => act(() => finish()) }
}

const done = (): RunEvent => ({ event: "done" })
const textResult = (data: string) => ({ type: "text", data })

beforeEach(() => {
  vi.resetAllMocks()
  useSession.setState(useSession.getInitialState(), true)
  useSession.setState({ sid: "s1", processes })
})
afterEach(cleanup)

describe("ProcessChecklist", () => {
  it("checks free processes, leaves LLM ones off and disables unavailable ones", () => {
    render(<ProcessChecklist filter={() => true} />)

    expect(screen.getByRole("checkbox", { name: "Missingness report" })).toBeChecked()
    expect(screen.getByRole("checkbox", { name: "Context aware cleaning plan" })).not.toBeChecked()
    expect(screen.getByRole("checkbox", { name: "Web context lookup" })).toBeDisabled()
  })

  it("lists only the processes the filter keeps", () => {
    render(<ProcessChecklist filter={(p) => p.cost === "llm"} />)

    expect(screen.queryByRole("checkbox", { name: "Missingness report" })).not.toBeInTheDocument()
    expect(screen.getByRole("checkbox", { name: "Context aware cleaning plan" })).toBeInTheDocument()
  })

  it("runs the checked processes and posts them to /runs", async () => {
    streamPostMock.mockResolvedValue()
    const user = userEvent.setup()
    render(<ProcessChecklist filter={() => true} />)

    await user.click(screen.getByRole("button", { name: "Run selected" }))

    expect(streamPostMock).toHaveBeenCalledTimes(1)
    const [url, body] = streamPostMock.mock.calls[0]
    expect(url).toBe("/api/sessions/s1/runs")
    expect(body).toEqual({ processes: ["missingness_report"] })
  })

  it("includes a process once the user ticks it, and honours runLabel", async () => {
    streamPostMock.mockResolvedValue()
    const user = userEvent.setup()
    render(<ProcessChecklist filter={() => true} runLabel="Run checks" />)

    await user.click(screen.getByRole("checkbox", { name: "Context aware cleaning plan" }))
    await user.click(screen.getByRole("button", { name: "Run checks" }))

    expect(streamPostMock.mock.calls[0][1]).toEqual({
      processes: ["missingness_report", "context_aware_cleaning_plan"],
    })
  })

  it("disables Run when nothing is selected", async () => {
    const user = userEvent.setup()
    render(<ProcessChecklist filter={() => true} />)

    await user.click(screen.getByRole("checkbox", { name: "Missingness report" }))

    expect(screen.getByRole("button", { name: "Run selected" })).toBeDisabled()
  })

  it("shows a skeleton while a process runs, then its card, and stores the result", async () => {
    const stream = controlledStream()
    const user = userEvent.setup()
    render(<ProcessChecklist filter={() => true} />)

    await user.click(screen.getByRole("button", { name: "Run selected" }))
    expect(screen.getByRole("status", { name: "Running Missingness report" })).toBeInTheDocument()

    await stream.emit({
      event: "process_result",
      name: "missingness_report",
      result: textResult("All columns are complete"),
      duration_ms: 12,
    })
    await stream.emit(done())
    await stream.finish()

    expect(screen.queryByRole("status", { name: /Running/ })).not.toBeInTheDocument()
    expect(screen.getByText("All columns are complete")).toBeInTheDocument()
    expect(useSession.getState().results.missingness_report).toEqual(textResult("All columns are complete"))
  })

  it("stores a process_error as an error result and renders its message", async () => {
    const stream = controlledStream()
    const user = userEvent.setup()
    render(<ProcessChecklist filter={() => true} />)

    await user.click(screen.getByRole("button", { name: "Run selected" }))
    await stream.emit({ event: "process_error", name: "missingness_report", message: "Boom" })
    await stream.finish()

    expect(useSession.getState().results.missingness_report).toEqual({ error: "Boom" })
    expect(screen.getByText("Boom")).toBeInTheDocument()
  })

  it("renders result cards in completion order, only for filtered processes", () => {
    useSession.setState({
      results: {
        context_aware_cleaning_plan: textResult("first"),
        web_context_lookup: textResult("hidden"),
        missingness_report: textResult("second"),
      },
    })
    render(<ProcessChecklist filter={(p) => p.name !== "web_context_lookup"} />)

    const headings = screen.getAllByRole("heading", { level: 3 }).map((h) => h.textContent)
    expect(headings).toEqual(["Context aware cleaning plan", "Missingness report"])
  })

  it("moves a re-run result to the end", async () => {
    const stream = controlledStream()
    useSession.setState({
      results: { missingness_report: textResult("old"), context_aware_cleaning_plan: textResult("other") },
    })
    const user = userEvent.setup()
    render(<ProcessChecklist filter={() => true} />)

    await user.click(screen.getByRole("button", { name: "Run selected" }))
    await stream.emit({
      event: "process_result",
      name: "missingness_report",
      result: textResult("new"),
      duration_ms: 1,
    })
    await stream.finish()

    expect(Object.keys(useSession.getState().results)).toEqual(["context_aware_cleaning_plan", "missingness_report"])
  })

  it("ignores events that arrive after the dataset changed", async () => {
    const stream = controlledStream()
    const user = userEvent.setup()
    render(<ProcessChecklist filter={() => true} />)

    await user.click(screen.getByRole("button", { name: "Run selected" }))
    const signal = streamPostMock.mock.calls[0][3]
    act(() => useSession.getState().resetForNewDataset())
    await stream.emit({
      event: "process_result",
      name: "missingness_report",
      result: textResult("stale"),
      duration_ms: 1,
    })
    await stream.finish()

    expect(signal.aborted).toBe(true)
    expect(useSession.getState().results).toEqual({})
  })

  it("untracks its controller when the stream ends", async () => {
    streamPostMock.mockResolvedValue()
    const user = userEvent.setup()
    render(<ProcessChecklist filter={() => true} />)

    await user.click(screen.getByRole("button", { name: "Run selected" }))

    await waitFor(() => expect(useSession.getState().controllers.size).toBe(0))
  })

  it("toasts the message when the run request is rejected and clears the skeleton", async () => {
    streamPostMock.mockRejectedValue(new ApiError(422, "Unknown process: nope"))
    const user = userEvent.setup()
    render(<ProcessChecklist filter={() => true} />)

    await user.click(screen.getByRole("button", { name: "Run selected" }))

    await waitFor(() => expect(toast.error).toHaveBeenCalledWith("Unknown process: nope"))
    expect(screen.queryByRole("status", { name: /Running/ })).not.toBeInTheDocument()
  })

  it("posts once on a double-click and keeps Run disabled while the selection runs", async () => {
    controlledStream()
    const user = userEvent.setup()
    render(<ProcessChecklist filter={() => true} />)

    await user.dblClick(screen.getByRole("button", { name: "Run selected" }))

    expect(streamPostMock).toHaveBeenCalledTimes(1)
    expect(screen.getByRole("button", { name: "Run selected" })).toBeDisabled()
  })

  it("keeps showing a run in flight after the checklist unmounts and remounts", async () => {
    controlledStream()
    const user = userEvent.setup()
    const first = render(<ProcessChecklist filter={() => true} />)
    await user.click(screen.getByRole("button", { name: "Run selected" }))

    first.unmount()
    render(<ProcessChecklist filter={() => true} />)

    expect(screen.getByRole("status", { name: "Running Missingness report" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Run selected" })).toBeDisabled()
  })

  it("shows the run duration in the card header after a result", async () => {
    const stream = controlledStream()
    const user = userEvent.setup()
    render(<ProcessChecklist filter={() => true} />)

    await user.click(screen.getByRole("button", { name: "Run selected" }))
    await stream.emit({
      event: "process_result",
      name: "missingness_report",
      result: textResult("ok"),
      duration_ms: 1500,
    })
    await stream.finish()

    expect(screen.getByText("1.5 s")).toBeInTheDocument()
  })

  it("omits the duration for results that came from the server", () => {
    useSession.setState({ results: { missingness_report: textResult("rehydrated") } })
    render(<ProcessChecklist filter={() => true} />)

    expect(screen.getByText("rehydrated")).toBeInTheDocument()
    expect(screen.queryByText(/\d (ms|s)$/)).not.toBeInTheDocument()
  })

  it("a run from before a dataset change does not clear a newer run's names", async () => {
    const old = controlledStream()
    const user = userEvent.setup()
    render(<ProcessChecklist filter={() => true} />)
    await user.click(screen.getByRole("button", { name: "Run selected" }))

    act(() => useSession.getState().resetForNewDataset())
    expect(useSession.getState().running.size).toBe(0)
    act(() => useSession.setState({ sid: "s2", processes }))
    const second = controlledStream()
    await user.click(screen.getByRole("button", { name: "Run selected" }))
    expect(useSession.getState().running.has("missingness_report")).toBe(true)

    // The first stream settles late (it was aborted); the new run must stay in flight.
    await old.finish()
    expect(useSession.getState().running.has("missingness_report")).toBe(true)
    await second.finish()
    expect(useSession.getState().running.size).toBe(0)
  })
})
