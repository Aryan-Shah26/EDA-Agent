import { cleanup, render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import type { DatasetProfile, ProcessInfo, TargetConfirmed } from "@/api/types"
import profileFixture from "@/test/fixtures/profile.json"

vi.mock("sonner", () => ({ toast: { error: vi.fn(), success: vi.fn() } }))
vi.mock("@/api/sse", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/api/sse")>()),
  streamPost: vi.fn(),
}))
vi.mock("@/api/client", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/api/client")>()),
  api: { getCandidates: vi.fn(), confirmTarget: vi.fn() },
}))
// jsdom has no canvas, so `vega-embed` is replaced by a stub that records every spec it is given.
const embed = vi.hoisted(() => vi.fn())
vi.mock("vega-embed", () => ({ default: embed }))

import { toast } from "sonner"
import { ApiError, api } from "@/api/client"
import { TargetTab } from "@/pages/TargetTab"
import { useSession } from "@/stores/session"

const mocked = vi.mocked(api)
const profile = profileFixture as unknown as DatasetProfile
const candidates = profile.target.candidates

const info = (name: string, requires_target: boolean): ProcessInfo => ({
  name,
  description: "",
  cost: "free",
  category: "statistic",
  requires_target,
  available: true,
  unavailable_reason: null,
})

const binary: TargetConfirmed = {
  column: "churned",
  problem_type: "binary_classification",
  class_counts: { "0": 4600, "1": 400 },
  health: {
    column: "churned",
    null_pct: 0,
    distinct_count: 2,
    n_classes: 2,
    minority_ratio: 0.08,
    flags: [{ code: "sparse_target", severity: "warning", detail: "Minority class is only 8% of rows" }],
    recommendations: ["use StratifiedKFold for cross-validation"],
  },
}

const regression: TargetConfirmed = {
  column: "monthly_spend",
  problem_type: "regression",
  class_counts: null,
  health: { column: "monthly_spend", null_pct: 0, distinct_count: 4223, flags: [], recommendations: [] },
}

type Spec = { data: { values: Record<string, unknown>[] } }
const specs = () => embed.mock.calls.map((call) => call[1] as Spec)

// Radix Select probes pointer capture and scrolls the active option into view; jsdom has neither.
Element.prototype.hasPointerCapture ??= () => false
Element.prototype.releasePointerCapture ??= () => {}
Element.prototype.scrollIntoView ??= () => {}

beforeEach(() => {
  vi.resetAllMocks()
  embed.mockImplementation(async () => ({
    view: { resize: () => ({ runAsync: async () => {} }), container: () => null },
    finalize: vi.fn(),
  }))
  useSession.setState(useSession.getInitialState(), true)
  useSession.setState({
    sid: "s1",
    profile,
    processes: [info("target_correlation_rank", true), info("missingness_report", false)],
  })
  mocked.getCandidates.mockResolvedValue(candidates)
})
afterEach(cleanup)

const tile = (label: string) => within(screen.getByRole("group", { name: label }))

describe("TargetTab", () => {
  it("lists candidates with score and reasons, and confirms only once one is picked", async () => {
    render(<TargetTab />)

    const churned = await screen.findByRole("radio", { name: /churned/ })
    expect(mocked.getCandidates).toHaveBeenCalledWith("s1")
    expect(within(churned).getByText("0.45")).toBeInTheDocument()
    expect(within(churned).getByText(/last column in dataset/)).toBeInTheDocument()
    expect(screen.getAllByRole("radio")).toHaveLength(candidates.length)
    expect(screen.getByRole("button", { name: "Confirm target" })).toBeDisabled()

    await userEvent.click(churned)

    expect(churned).toBeChecked()
    expect(screen.getByRole("button", { name: "Confirm target" })).toBeEnabled()
  })

  it("lets a column that is not a candidate be picked from the select", async () => {
    mocked.confirmTarget.mockResolvedValue(regression)
    render(<TargetTab />)
    await screen.findByRole("radio", { name: /churned/ })

    await userEvent.click(screen.getByRole("combobox", { name: "Target column" }))
    await userEvent.click(await screen.findByRole("option", { name: "monthly_spend" }))
    await userEvent.click(screen.getByRole("button", { name: "Confirm target" }))

    await waitFor(() => expect(mocked.confirmTarget).toHaveBeenCalledWith("s1", "monthly_spend"))
  })

  it("shows the problem type, class balance, flags and recommendations after confirming a binary target", async () => {
    mocked.confirmTarget.mockResolvedValue(binary)
    render(<TargetTab />)

    await userEvent.click(await screen.findByRole("radio", { name: /churned/ }))
    await userEvent.click(screen.getByRole("button", { name: "Confirm target" }))

    expect(await screen.findByText("Binary classification")).toBeInTheDocument()
    expect(mocked.confirmTarget).toHaveBeenCalledWith("s1", "churned")
    expect(screen.getByText("use StratifiedKFold for cross-validation")).toBeInTheDocument()
    const flag = screen.getByText("Minority class is only 8% of rows")
    expect(flag.closest("li")).toHaveClass("text-warning")
    await waitFor(() => expect(specs()).toHaveLength(1))
    expect(specs()[0].data.values).toEqual([
      { class: "0", count: 4600 },
      { class: "1", count: 400 },
    ])
    expect(screen.queryByRole("group", { name: "Mean" })).not.toBeInTheDocument()
  })

  it("keeps profile.target in sync so the AutoML tab and Analyses see the confirmation", async () => {
    mocked.confirmTarget.mockResolvedValue(binary)
    render(<TargetTab />)

    await userEvent.click(await screen.findByRole("radio", { name: /churned/ }))
    await userEvent.click(screen.getByRole("button", { name: "Confirm target" }))
    await screen.findByText("Binary classification")

    expect(useSession.getState().profile?.target).toMatchObject({
      column: "churned",
      confirmed_by_user: true,
      health: binary.health,
    })
  })

  it("shows min, max, mean and std tiles instead of a chart for a regression target", async () => {
    mocked.confirmTarget.mockResolvedValue(regression)
    render(<TargetTab />)

    await userEvent.click(await screen.findByRole("radio", { name: /churned/ }))
    await userEvent.click(screen.getByRole("combobox", { name: "Target column" }))
    await userEvent.click(await screen.findByRole("option", { name: "monthly_spend" }))
    await userEvent.click(screen.getByRole("button", { name: "Confirm target" }))

    expect(await screen.findByText("Regression")).toBeInTheDocument()
    expect(tile("Min").getByText("3.92")).toBeInTheDocument()
    expect(tile("Max").getByText("11,798.45")).toBeInTheDocument()
    expect(tile("Mean").getByText("75.7302")).toBeInTheDocument()
    expect(tile("Std").getByText("326.8211")).toBeInTheDocument()
    expect(specs()).toHaveLength(0)
  })

  it("lists only the requires_target processes in the checklist", async () => {
    render(<TargetTab />)

    expect(await screen.findByRole("checkbox", { name: "Target correlation rank" })).toBeInTheDocument()
    expect(screen.queryByRole("checkbox", { name: "Missingness report" })).not.toBeInTheDocument()
  })

  it("toasts the server's message and shows no result when confirmation is rejected", async () => {
    mocked.confirmTarget.mockRejectedValue(new ApiError(422, "Unknown column: ghost"))
    render(<TargetTab />)

    await userEvent.click(await screen.findByRole("radio", { name: /churned/ }))
    await userEvent.click(screen.getByRole("button", { name: "Confirm target" }))

    await waitFor(() => expect(toast.error).toHaveBeenCalledWith("Unknown column: ghost"))
    expect(screen.queryByText("Binary classification")).not.toBeInTheDocument()
    expect(useSession.getState().profile?.target.confirmed_by_user).toBe(false)
  })

  it("restores the audit from the server when the dataset already has a confirmed target", async () => {
    useSession.setState({
      profile: { ...profile, target: { ...profile.target, column: "churned", confirmed_by_user: true, health: binary.health } },
    })
    mocked.confirmTarget.mockResolvedValue(binary)
    render(<TargetTab />)

    expect(await screen.findByText("Binary classification")).toBeInTheDocument()
    expect(mocked.confirmTarget).toHaveBeenCalledWith("s1", "churned")
    expect(screen.getByRole("radio", { name: /churned/ })).toBeChecked()
  })

  it("drops a confirmation that arrives after the dataset changed", async () => {
    let resolve!: (c: TargetConfirmed) => void
    mocked.confirmTarget.mockReturnValue(new Promise((r) => (resolve = r)))
    render(<TargetTab />)
    await userEvent.click(await screen.findByRole("radio", { name: /churned/ }))
    await userEvent.click(screen.getByRole("button", { name: "Confirm target" }))

    useSession.getState().resetForNewDataset()
    resolve(binary)
    await new Promise((r) => setTimeout(r, 0))

    expect(useSession.getState().targetInfo).toBeNull()
  })
})
