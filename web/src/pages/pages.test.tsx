import { cleanup, render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import type { DatasetProfile, ProcessInfo } from "@/api/types"

vi.mock("sonner", () => ({ toast: { error: vi.fn() } }))
vi.mock("@/api/sse", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/api/sse")>()),
  streamPost: vi.fn(),
}))
// jsdom has no canvas, so charts are stubbed out.
vi.mock("vega-embed", () => ({
  default: vi.fn(async () => ({
    view: { resize: () => ({ runAsync: async () => {} }), container: () => null },
    finalize: vi.fn(),
  })),
}))

import { streamPost } from "@/api/sse"
import { AnalysesTab } from "@/pages/AnalysesTab"
import { AutomlTab } from "@/pages/AutomlTab"
import { useSession } from "@/stores/session"

const streamPostMock = vi.mocked(streamPost)

const info = (name: string, category: string, extra: Partial<ProcessInfo> = {}): ProcessInfo => ({
  name,
  description: "",
  cost: "free",
  category,
  requires_target: false,
  available: true,
  unavailable_reason: null,
  ...extra,
})

const processes: ProcessInfo[] = [
  info("missingness_report", "statistic"),
  info("target_correlation_rank", "statistic", { requires_target: true }),
  info("correlation_matrix", "visualization"),
  info("data_cleaning_plan", "model_suggestion"),
  info("run_automl_suite", "automl"),
]

const profileWith = (confirmed: boolean) =>
  ({ target: { column: "churned", confirmed_by_user: confirmed, candidates: [], health: null } }) as unknown as DatasetProfile

beforeEach(() => {
  vi.resetAllMocks()
  useSession.setState(useSession.getInitialState(), true)
  useSession.setState({ sid: "s1", processes })
})
afterEach(cleanup)

describe("AnalysesTab", () => {
  it("starts on Statistics and leaves out target-dependent processes", () => {
    render(<AnalysesTab />)

    expect(screen.getByRole("checkbox", { name: "Missingness report" })).toBeInTheDocument()
    expect(screen.queryByRole("checkbox", { name: "Target correlation rank" })).not.toBeInTheDocument()
    expect(screen.queryByRole("checkbox", { name: "Correlation matrix" })).not.toBeInTheDocument()
  })

  it("switches the list with the segmented control", async () => {
    const user = userEvent.setup()
    render(<AnalysesTab />)

    await user.click(screen.getByRole("radio", { name: "Visuals" }))
    expect(screen.getByRole("checkbox", { name: "Correlation matrix" })).toBeInTheDocument()
    expect(screen.queryByRole("checkbox", { name: "Missingness report" })).not.toBeInTheDocument()

    await user.click(screen.getByRole("radio", { name: "Cleaning and features" }))
    expect(screen.getByRole("checkbox", { name: "Data cleaning plan" })).toBeInTheDocument()
  })
})

describe("AutomlTab", () => {
  it("asks for a confirmed target first", () => {
    useSession.setState({ profile: profileWith(false) })
    render(<AutomlTab />)

    expect(screen.getByText("Confirm a target in the Target tab first.")).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Run AutoML" })).not.toBeInTheDocument()
  })

  it("runs the AutoML suite and shows the sample-based badge on the card", async () => {
    streamPostMock.mockImplementation(async (_url, _body, onEvent) => {
      onEvent({
        event: "process_result",
        name: "run_automl_suite",
        result: { type: "text", data: "Leaderboard ready" },
        duration_ms: 5,
      } as never)
      onEvent({ event: "done" } as never)
    })
    useSession.setState({ profile: profileWith(true) })
    const user = userEvent.setup()
    render(<AutomlTab />)

    await user.click(screen.getByRole("button", { name: "Run AutoML" }))

    expect(streamPostMock.mock.calls[0][1]).toEqual({ processes: ["run_automl_suite"] })
    expect(await screen.findByText("Leaderboard ready")).toBeInTheDocument()
    expect(screen.getByText("Sample-based baseline")).toBeInTheDocument()
  })

  it("still shows a run in flight, with the button disabled, after remounting the tab", async () => {
    streamPostMock.mockImplementation(() => new Promise<void>(() => {}))
    useSession.setState({ profile: profileWith(true) })
    const user = userEvent.setup()
    const first = render(<AutomlTab />)
    await user.click(screen.getByRole("button", { name: "Run AutoML" }))

    first.unmount()
    render(<AutomlTab />)

    expect(screen.getByRole("status", { name: "Running Run automl suite" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Run AutoML" })).toBeDisabled()
    expect(streamPostMock).toHaveBeenCalledTimes(1)
  })

  it("shows the duration on the card", async () => {
    streamPostMock.mockImplementation(async (_url, _body, onEvent) => {
      onEvent({
        event: "process_result",
        name: "run_automl_suite",
        result: { type: "text", data: "Leaderboard ready" },
        duration_ms: 2400,
      } as never)
      onEvent({ event: "done" } as never)
    })
    useSession.setState({ profile: profileWith(true) })
    const user = userEvent.setup()
    render(<AutomlTab />)

    await user.click(screen.getByRole("button", { name: "Run AutoML" }))

    expect(await screen.findByText("2.4 s")).toBeInTheDocument()
  })
})
