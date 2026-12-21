import { cleanup, render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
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

  it("sends the key, then clears the field and shows the session is using it", async () => {
    const setGroqKey = vi.fn(async () => {
      useSession.setState((s) => ({ settings: { ...s.settings, custom_groq_key: true } }))
      return true
    })
    useSession.setState({ setGroqKey })
    await openWithStatus("idle")

    const field = screen.getByLabelText("Your Groq API key (optional)")
    expect(field).toHaveAttribute("type", "password")
    await userEvent.type(field, "gsk_test")
    await userEvent.click(screen.getByRole("button", { name: "Save" }))

    expect(setGroqKey).toHaveBeenCalledWith("gsk_test")
    expect(field).toHaveValue("")
    expect(screen.getByText(/Using your key for this session/)).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Remove my key" })).toBeEnabled()
  })

  it("keeps the typed key when the server rejects it", async () => {
    useSession.setState({ setGroqKey: vi.fn(async () => false) })
    await openWithStatus("idle")

    const field = screen.getByLabelText("Your Groq API key (optional)")
    await userEvent.type(field, "gsk_bad")
    await userEvent.click(screen.getByRole("button", { name: "Save" }))

    expect(field).toHaveValue("gsk_bad")
    expect(screen.getByText(/Using the demo key/)).toBeInTheDocument()
  })

  it("locks the key field while the chat is streaming", async () => {
    await openWithStatus("streaming")
    expect(screen.getByLabelText("Your Groq API key (optional)")).toBeDisabled()
  })
})
