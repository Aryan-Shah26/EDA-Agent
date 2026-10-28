/**
 * Runs processes through `POST /runs` and streams their results into the session
 * store (spec §3.4, §5.2).
 *
 * The stream's controller is tracked, so a dataset change aborts it, and every event
 * also checks the `generation` the run started under: anything that lands after the
 * dataset changed is dropped rather than written into the new dataset's results.
 * In-flight names live in the store (not component state), so the skeletons and the
 * disabled Run buttons survive the tab or segment that started the run unmounting,
 * and a name already running is never posted twice (no double-click or tab-return
 * duplicate of an expensive run). A run only clears the names it still owns.
 */
import { useCallback } from "react"
import { toast } from "sonner"
import { streamPost } from "@/api/sse"
import type { RunEvent } from "@/api/types"
import { useSession } from "@/stores/session"

export function useRun(): { run: (names: string[]) => Promise<void>; running: Set<string> } {
  const running = useSession((s) => s.running)

  const run = useCallback(async (requested: string[]) => {
    const { sid, generation, track, untrack, markRunning, markDone, recordResult, handleSessionGone } =
      useSession.getState()
    const names = requested.filter((n) => !useSession.getState().running.has(n))
    if (!sid || names.length === 0) return

    const controller = new AbortController()
    track(controller)
    markRunning(names)
    const pending = new Set(names)
    const stale = () => useSession.getState().generation !== generation

    try {
      await streamPost<RunEvent>(
        `/api/sessions/${encodeURIComponent(sid)}/runs`,
        { processes: names },
        (e) => {
          if (stale()) return
          if (e.event === "process_result") {
            recordResult(e.name, e.result, e.duration_ms)
          } else if (e.event === "process_error") {
            recordResult(e.name, { error: e.message })
          } else {
            return
          }
          pending.delete(e.name)
          markDone([e.name])
        },
        controller.signal,
      )
    } catch (e) {
      // A vanished session (server restart) starts a new one instead of a plain error.
      if (!stale() && !handleSessionGone(e)) toast.error(e instanceof Error ? e.message : "The run failed")
    } finally {
      untrack(controller)
      // After a dataset change the store already cleared `running`; touching it would
      // wrongly clear a newer run's names.
      if (!stale()) markDone(pending)
    }
  }, [])

  return { run, running }
}
