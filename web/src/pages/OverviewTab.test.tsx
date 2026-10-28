import { cleanup, render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import type { DatasetProfile, Flag, ProcessInfo } from "@/api/types"
import profileFixture from "@/test/fixtures/profile.json"

vi.mock("sonner", () => ({ toast: { error: vi.fn(), success: vi.fn() } }))
vi.mock("@/api/sse", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/api/sse")>()),
  streamPost: vi.fn(),
}))
vi.mock("@/api/client", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/api/client")>()),
  api: { uploadDictionary: vi.fn(), uploadImage: vi.fn(), getDataset: vi.fn() },
}))

import { toast } from "sonner"
import { ApiError, api } from "@/api/client"
import { OverviewTab } from "@/pages/OverviewTab"
import { useSession } from "@/stores/session"

const mocked = vi.mocked(api)
const profile = profileFixture as unknown as DatasetProfile

const info = (name: string, extra: Partial<ProcessInfo> = {}): ProcessInfo => ({
  name,
  description: "",
  cost: "free",
  category: "context",
  requires_target: false,
  available: true,
  unavailable_reason: null,
  ...extra,
})

const withFlags = (flags: Flag[]): DatasetProfile => ({ ...profile, flags })

beforeEach(() => {
  vi.resetAllMocks()
  useSession.setState(useSession.getInitialState(), true)
  useSession.setState({
    sid: "s1",
    profile,
    processes: [info("data_context_summary"), info("missingness_report", { category: "statistic" })],
  })
})
afterEach(cleanup)

const tile = (label: string) => within(screen.getByRole("group", { name: label }))

describe("OverviewTab", () => {
  it("shows the stat tiles from the profile", () => {
    render(<OverviewTab />)

    expect(tile("Rows").getByText("5,000")).toBeInTheDocument()
    expect(tile("Columns").getByText("14")).toBeInTheDocument()
    expect(tile("Missing cells").getByText("5.77%")).toBeInTheDocument()
    expect(tile("Flags").getByText("1")).toBeInTheDocument()
  })

  it("lists one dictionary row per column and a 10-row preview", () => {
    render(<OverviewTab />)

    const dictionary = within(screen.getByRole("region", { name: "Column dictionary" }))
    expect(dictionary.getAllByRole("row")).toHaveLength(1 + 14)
    for (const header of ["Column", "Type", "Nulls", "Min", "Max", "Mean", "Std", "Distinct", "Optimization", "Description"]) {
      expect(dictionary.getByRole("columnheader", { name: header })).toBeInTheDocument()
    }
    expect(dictionary.getAllByText("Downcast to float16").length).toBeGreaterThan(0)

    const preview = within(screen.getByRole("region", { name: "Preview" }))
    expect(preview.getAllByRole("row")).toHaveLength(1 + 10)
  })

  it("heads the preview with the raw column names in dataset order", () => {
    render(<OverviewTab />)

    const preview = within(screen.getByRole("region", { name: "Preview" }))
    const headers = preview.getAllByRole("columnheader").map((h) => h.textContent)
    expect(headers).toEqual(profile.columns.map((c) => c.name))
    expect(headers).toContain("customer_id")
  })

  it("styles flags by severity, most severe first", () => {
    useSession.setState({
      profile: withFlags([
        { code: "constant_column", severity: "info", message: "staff_account never varies", column: "staff_account" },
        { code: "high_nulls", severity: "warning", message: "discount_code is mostly empty", column: "discount_code" },
        { code: "target_leak", severity: "critical", message: "referrals leaks the target", column: "referrals" },
      ]),
    })
    render(<OverviewTab />)

    const items = within(screen.getByRole("list", { name: "Flags" })).getAllByRole("listitem")
    expect(items.map((li) => li.textContent)).toEqual([
      expect.stringContaining("referrals leaks the target"),
      expect.stringContaining("discount_code is mostly empty"),
      expect.stringContaining("staff_account never varies"),
    ])
    expect(items[0]).toHaveClass("text-destructive")
    expect(items[1]).toHaveClass("text-warning")
    expect(items[2]).toHaveClass("text-muted-foreground")
  })

  it("names the flagged column before the message", () => {
    useSession.setState({
      profile: withFlags([
        { code: "constant_column", severity: "info", message: "Only one distinct value", column: "staff_account" },
        { code: "duplicate_rows", severity: "warning", message: "12 duplicate rows", column: null },
      ]),
    })
    render(<OverviewTab />)

    const items = within(screen.getByRole("list", { name: "Flags" })).getAllByRole("listitem")
    expect(items.map((li) => li.textContent)).toEqual([
      "12 duplicate rows",
      "staff_account — Only one distinct value",
    ])
  })

  it("says so when there are no flags", () => {
    useSession.setState({ profile: withFlags([]) })
    render(<OverviewTab />)

    expect(screen.queryByRole("list", { name: "Flags" })).not.toBeInTheDocument()
    expect(screen.getByText("No data-quality flags.")).toBeInTheDocument()
  })

  it("uploads a dictionary, toasts the mapped count and refreshes the profile", async () => {
    mocked.uploadDictionary.mockResolvedValue({ mapped: { plan: "Subscription tier", region: "Sales region" } })
    const refreshed = {
      ...profile,
      columns: profile.columns.map((c) => (c.name === "plan" ? { ...c, description: "Subscription tier" } : c)),
    }
    mocked.getDataset.mockResolvedValue(refreshed)
    render(<OverviewTab />)

    await userEvent.upload(
      screen.getByLabelText("Upload data dictionary"),
      new File(["plan: tier"], "dictionary.txt", { type: "text/plain" }),
    )

    await waitFor(() => expect(toast.success).toHaveBeenCalledWith("Mapped context for 2 columns"))
    expect(mocked.uploadDictionary).toHaveBeenCalledWith("s1", expect.any(File))
    expect(mocked.getDataset).toHaveBeenCalledWith("s1")
    expect(await screen.findByText("Subscription tier")).toBeInTheDocument()
  })

  it("toasts the server's reason when the dictionary upload fails", async () => {
    mocked.uploadDictionary.mockRejectedValue(new ApiError(422, "No API key configured"))
    render(<OverviewTab />)

    await userEvent.upload(screen.getByLabelText("Upload data dictionary"), new File(["x"], "d.md"))

    await waitFor(() => expect(toast.error).toHaveBeenCalledWith("No API key configured"))
    expect(mocked.getDataset).not.toHaveBeenCalled()
  })

  it("offers image upload only when an LLM process is available", async () => {
    const first = render(<OverviewTab />)
    expect(screen.queryByLabelText("Upload image")).not.toBeInTheDocument()
    first.unmount()

    useSession.setState({
      processes: [info("describe_image", { cost: "llm", available: false, unavailable_reason: "No API key" })],
    })
    const second = render(<OverviewTab />)
    expect(screen.queryByLabelText("Upload image")).not.toBeInTheDocument()
    second.unmount()

    useSession.setState({ processes: [info("context_aware_cleaning_plan", { cost: "llm" })] })
    mocked.uploadImage.mockResolvedValue({ label: "chart.png", description: "A bar chart" })
    render(<OverviewTab />)

    await userEvent.upload(screen.getByLabelText("Upload image"), new File(["png"], "chart.png", { type: "image/png" }))

    await waitFor(() => expect(toast.success).toHaveBeenCalledWith("Added image context: chart.png"))
    expect(mocked.uploadImage).toHaveBeenCalledWith("s1", expect.any(File))
  })

  it("lists only the context processes in the checklist", () => {
    render(<OverviewTab />)

    expect(screen.getByRole("checkbox", { name: "Data context summary" })).toBeInTheDocument()
    expect(screen.queryByRole("checkbox", { name: "Missingness report" })).not.toBeInTheDocument()
  })
})
