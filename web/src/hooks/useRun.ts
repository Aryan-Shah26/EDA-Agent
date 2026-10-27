/**
 * Runs processes through `POST /runs` and streams their results into the session
 * store (spec §3.4, §5.2).
 *
 * The stream's controller is tracked, so a dataset change aborts it, and every event
 * also checks the `generation` the run started under: anything that lands after the
 * dataset changed is dropped rather than written into the new dataset's results.
 * A result is deleted before being re-added so the store's key order is completion
 * order, which is how the cards are listed. `running` is local to the caller: it
 * drives skeleton cards for names whose result has not arrived yet.
 */
import { useCallback, useState } from "react"
import { toast } from "sonner"
import { streamPost } from "@/api/sse"
import type { ProcessOutcome, RunEvent } from "@/api/types"
import { useSession } from "@/stores/session"

function withoutKey<T>(record: Record<string, T>, key: string): Record<string, T> {
  const { [key]: _dropped, ...rest } = record
  return rest
}

function putResult(name: string, outcome: ProcessOutcome): void {
  useSession.setState((s) => ({ results: { ...withoutKey(s.results, name), [name]: outcome } }))
}

export function useRun(): { run: (names: string[]) => Promise<void>; running: Set<string> } {
  const [running, setRunning] = useState<Set<string>>(() => new Set())

  const finish = useCallback((names: Iterable<string>) => {
    setRunning((prev) => {
      const next = new Set(prev)
      for (const n of names) next.delete(n)
      return next
    })
  }, [])

  const run = useCallback(
    async (names: string[]) => {
      const { sid, generation, track, untrack } = useSession.getState()
      if (!sid || names.length === 0) return

      const controller = new AbortController()
      track(controller)
      setRunning((prev) => new Set([...prev, ...names]))
      const stale = () => useSession.getState().generation !== generation

      try {
        await streamPost<RunEvent>(
          `/api/sessions/${encodeURIComponent(sid)}/runs`,
          { processes: names },
          (e) => {
            if (stale()) return
            if (e.event === "process_result") {
              putResult(e.name, e.result)
              finish([e.name])
            } else if (e.event === "process_error") {
              putResult(e.name, { error: e.message })
              finish([e.name])
            }
          },
          controller.signal,
        )
      } catch (e) {
        if (!stale()) toast.error(e instanceof Error ? e.message : "The run failed")
      } finally {
        untrack(controller)
        finish(names)
      }
    },
    [finish],
  )

  return { run, running }
}
