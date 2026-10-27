/**
 * AutoML tab (spec §5.2): runs `run_automl_suite` against the confirmed target and
 * shows the leaderboard and importances in one card. The suite trains on a sample, so
 * the card carries a "Sample-based baseline" badge. Without a confirmed target there
 * is nothing to train on, so the tab only points the user at the Target tab.
 */
import { Loader2Icon, PlayIcon } from "lucide-react"
import { humanize } from "@/charts/fields"
import { ResultCard } from "@/components/ResultCard"
import { Button } from "@/components/ui/button"
import { Skeleton } from "@/components/ui/skeleton"
import { useRun } from "@/hooks/useRun"
import { useSession } from "@/stores/session"

const PROCESS = "run_automl_suite"

export function AutomlTab() {
  const target = useSession((s) => s.profile?.target)
  const info = useSession((s) => s.processes.find((p) => p.name === PROCESS))
  const result = useSession((s) => s.results[PROCESS])
  const durationMs = useSession((s) => s.durations[PROCESS])
  const { run, running } = useRun()

  if (!target?.column || !target.confirmed_by_user) {
    return <p className="text-sm text-muted-foreground">Confirm a target in the Target tab first.</p>
  }

  const busy = running.has(PROCESS)
  const unavailable = info && !info.available
  return (
    <div className="flex flex-col gap-4">
      <div className="flex items-center gap-3">
        <Button size="sm" disabled={busy || unavailable} onClick={() => void run([PROCESS])}>
          {busy ? <Loader2Icon className="animate-spin" /> : <PlayIcon />}
          Run AutoML
        </Button>
        <span className="text-sm text-muted-foreground">
          {unavailable ? (info.unavailable_reason ?? "Unavailable") : `Target: ${target.column}`}
        </span>
      </div>
      {busy && (
        <div role="status" aria-label={`Running ${humanize(PROCESS)}`} className="rounded-xl border bg-card p-4">
          <Skeleton className="mb-3 h-4 w-1/3" />
          <Skeleton className="h-48" />
        </div>
      )}
      {!busy && result && (
        <ResultCard
          title={humanize(PROCESS)}
          result={result}
          cost={info?.cost}
          durationMs={durationMs}
          badge="Sample-based baseline"
        />
      )}
    </div>
  )
}
