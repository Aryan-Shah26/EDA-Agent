/**
 * Compact checklist of backend processes plus their result cards (spec §5.2).
 *
 * Shared by Analyses, Overview (`context`) and Target (`requires_target`): the caller
 * passes a `filter` over the process catalogue. Free processes start checked and
 * LLM/network ones unchecked, so a plain "Run" never spends tokens or hits the network
 * unasked; unavailable rows are disabled with their reason as the tooltip. Below the
 * list, cards for the filtered processes: skeletons for names still running, then
 * finished results in completion order (the order of the store's `results` keys).
 */
import { useState } from "react"
import { PlayIcon } from "lucide-react"
import type { ProcessInfo } from "@/api/types"
import { humanize } from "@/charts/fields"
import { COST_BADGE, ResultCard } from "@/components/ResultCard"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Checkbox } from "@/components/ui/checkbox"
import { Skeleton } from "@/components/ui/skeleton"
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip"
import { useRun } from "@/hooks/useRun"
import { cn } from "@/lib/utils"
import { useSession } from "@/stores/session"

export interface ProcessChecklistProps {
  filter: (p: ProcessInfo) => boolean
  runLabel?: string
}

const defaultChecked = (p: ProcessInfo) => p.cost === "free" && p.available

function Row({ process, checked, onChange }: { process: ProcessInfo; checked: boolean; onChange: (v: boolean) => void }) {
  const label = humanize(process.name)
  const tip = process.available ? process.description : (process.unavailable_reason ?? "Unavailable")
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <label
          className={cn(
            "flex items-center gap-2.5 rounded-md px-2 py-1.5 text-sm hover:bg-muted/50",
            process.available ? "cursor-pointer text-foreground" : "cursor-not-allowed text-muted-foreground",
          )}
        >
          <Checkbox
            checked={checked}
            disabled={!process.available}
            onCheckedChange={(v) => onChange(v === true)}
            aria-label={label}
          />
          <span className="flex-1">{label}</span>
          <Badge variant="outline" className={COST_BADGE[process.cost].className}>
            {COST_BADGE[process.cost].label}
          </Badge>
        </label>
      </TooltipTrigger>
      <TooltipContent side="left">{tip}</TooltipContent>
    </Tooltip>
  )
}

function SkeletonCard({ name }: { name: string }) {
  return (
    <div role="status" aria-label={`Running ${humanize(name)}`} className="rounded-xl border bg-card p-4">
      <Skeleton className="mb-3 h-4 w-1/3" />
      <Skeleton className="h-32" />
    </div>
  )
}

export function ProcessChecklist({ filter, runLabel = "Run selected" }: ProcessChecklistProps) {
  const processes = useSession((s) => s.processes)
  const results = useSession((s) => s.results)
  const durations = useSession((s) => s.durations)
  const { run, running } = useRun()
  // Only the user's explicit toggles are stored; everything else follows `defaultChecked`.
  const [overrides, setOverrides] = useState<Record<string, boolean>>({})

  const shown = processes.filter(filter)
  const byName = new Map(shown.map((p) => [p.name, p]))
  const isChecked = (p: ProcessInfo) => p.available && (overrides[p.name] ?? defaultChecked(p))
  const selected = shown.filter(isChecked).map((p) => p.name)
  const selectionRunning = selected.some((name) => running.has(name))
  const runningShown = shown.filter((p) => running.has(p.name)).map((p) => p.name)
  const finished = Object.keys(results).filter((name) => byName.has(name) && !running.has(name))

  return (
    <div className="flex flex-col gap-4">
      <TooltipProvider>
        <div className="flex flex-col gap-1">
          {shown.map((p) => (
            <Row
              key={p.name}
              process={p}
              checked={isChecked(p)}
              onChange={(v) => setOverrides((prev) => ({ ...prev, [p.name]: v }))}
            />
          ))}
        </div>
      </TooltipProvider>
      <div>
        <Button size="sm" disabled={selected.length === 0 || selectionRunning} onClick={() => void run(selected)}>
          <PlayIcon />
          {runLabel}
        </Button>
      </div>
      {(runningShown.length > 0 || finished.length > 0) && (
        <div className="flex flex-col gap-4">
          {runningShown.map((name) => (
            <SkeletonCard key={name} name={name} />
          ))}
          {finished.map((name) => (
            <ResultCard
              key={name}
              title={humanize(name)}
              result={results[name]}
              cost={byName.get(name)?.cost}
              durationMs={durations[name]}
            />
          ))}
        </div>
      )}
    </div>
  )
}
