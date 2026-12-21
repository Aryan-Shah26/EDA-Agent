import { cleanup, render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, beforeEach, describe, expect, it } from "vitest"
import type { ChatStatus } from "@/stores/chatReducer"
import { useSession } from "@/stores/session"
import { SettingsPopover } from "./SettingsPopover"

beforeEach(() => useSession.setState(useSession.getInitialState(), true))
afterEach(cleanup)

async function openWithStatus(status: ChatStatus) {
  useSession.setState((s) => ({ chat: { ...s.chat, status } }))
  render(<SettingsPopover />)
  await userEvent.click(screen.getByRole("button", { name: "Settings" }))
}

describe("SettingsPopover", () => {
  it.each(["streaming", "awaiting_approval"] as const)("locks the switches while the chat is %s", async (status) => {
    await openWithStatus(status)

    expect(screen.getByRole("switch", { name: "Run generated code (sandboxed)" })).toBeDisabled()
    expect(screen.getByRole("switch", { name: "Approve each tool call" })).toBeDisabled()
  })

  it("enables the switches when the chat is idle", async () => {
    await openWithStatus("idle")

    expect(screen.getByRole("switch", { name: "Run generated code (sandboxed)" })).toBeEnabled()
    expect(screen.getByRole("switch", { name: "Approve each tool call" })).toBeEnabled()
  })
})
