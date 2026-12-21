import { cleanup, render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

vi.mock("@/pages/OverviewTab", () => ({
  OverviewTab: () => {
    throw new Error("render bug")
  },
}))

import { useSession } from "@/stores/session"
import { PanelErrorBoundary } from "./PanelErrorBoundary"
import { Workspace } from "./Workspace"

const FALLBACK = "This panel couldn't be displayed."

function Broken(): never {
  throw new Error("render bug")
}

beforeEach(() => {
  useSession.setState(useSession.getInitialState(), true)
  // React and the boundary log caught render errors; keep the test output clean.
  vi.spyOn(console, "error").mockImplementation(() => {})
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe("PanelErrorBoundary", () => {
  it("replaces a throwing panel with a message and a reload button", async () => {
    const reload = vi.fn()
    render(
      <PanelErrorBoundary onReload={reload}>
        <Broken />
      </PanelErrorBoundary>,
    )

    expect(screen.getByRole("alert")).toHaveTextContent(FALLBACK)
    await userEvent.click(screen.getByRole("button", { name: "Reload" }))
    expect(reload).toHaveBeenCalledTimes(1)
  })

  it("keeps the rest of the workspace when one tab page throws", () => {
    render(<Workspace />)

    expect(screen.getByRole("alert")).toHaveTextContent(FALLBACK)
    expect(screen.getByRole("tab", { name: "Target" })).toBeInTheDocument()
    expect(screen.getByRole("textbox")).toBeInTheDocument() // the chat composer still renders
  })
})
