import { renderHook } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import type { DatasetProfile } from "@/api/types"

vi.mock("sonner", () => ({ toast: { error: vi.fn() } }))
vi.mock("@/api/sse", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/api/sse")>()),
  streamPost: vi.fn(),
}))
vi.mock("@/api/client", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/api/client")>()
  return { ...actual, api: { createSession: vi.fn() } }
})

import { toast } from "sonner"
import { ApiError, api } from "@/api/client"
import { streamPost } from "@/api/sse"
import { useSession } from "@/stores/session"
import { useRun } from "./useRun"

const profile = { source_name: "churn.csv", n_rows: 5000, n_cols: 14, flags: [] } as unknown as DatasetProfile

beforeEach(() => {
  vi.resetAllMocks()
  sessionStorage.clear()
  useSession.setState(useSession.getInitialState(), true)
})

describe("useRun", () => {
  it("starts a new session when the run gets 404 Session not found", async () => {
    sessionStorage.setItem("eda.sid", "s-old")
    useSession.setState({ sid: "s-old", profile })
    vi.mocked(streamPost).mockRejectedValueOnce(new ApiError(404, "Session not found"))
    vi.mocked(api.createSession).mockResolvedValue({ session_id: "s-new" })
    const { result } = renderHook(() => useRun())

    await result.current.run(["missingness_report"])

    await vi.waitFor(() => expect(useSession.getState().sid).toBe("s-new"))
    expect(sessionStorage.getItem("eda.sid")).toBe("s-new")
    expect(useSession.getState().profile).toBeNull()
    expect(useSession.getState().running.size).toBe(0)
    expect(toast.error).toHaveBeenCalledTimes(1)
    expect(toast.error).toHaveBeenCalledWith("The server restarted. Load a dataset to continue.")
  })

  it("toasts other run failures", async () => {
    useSession.setState({ sid: "s1", profile })
    vi.mocked(streamPost).mockRejectedValueOnce(new ApiError(500, "Something went wrong on the server"))
    const { result } = renderHook(() => useRun())

    await result.current.run(["missingness_report"])

    expect(toast.error).toHaveBeenCalledWith("Something went wrong on the server")
    expect(api.createSession).not.toHaveBeenCalled()
    expect(useSession.getState().sid).toBe("s1")
  })
})
