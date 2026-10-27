/**
 * Target tab (spec §5.2): pick the column to predict, see how healthy it is, run the
 * target-dependent analyses.
 *
 * Candidates come from the server's heuristics, but any column can be chosen through
 * the select. Confirming calls `PUT /target`; the answer (problem type, exact class
 * counts, health audit) lives in the session store, not here, so it survives tab
 * switches and also keeps `profile.target` in sync for the AutoML tab's guard. The
 * profile alone doesn't carry problem type or class counts, so after a page reload
 * (profile says "confirmed", store is empty) the confirmation is silently repeated:
 * the PUT is idempotent. Classification targets get a class-balance chart plus the
 * health flags and recommendations; regression targets get min/max/mean/std tiles.
 */
import { useEffect, useMemo, useState, type ReactNode } from "react"
import { AlertTriangleIcon, InfoIcon, Loader2Icon, OctagonAlertIcon } from "lucide-react"
import { toast } from "sonner"
import { api } from "@/api/client"
import type { ColumnProfile, ProblemType, Severity, TargetCandidate, TargetConfirmed } from "@/api/types"
import { humanize } from "@/charts/fields"
import { VegaChart, type Spec } from "@/charts/VegaChart"
import { ProcessChecklist } from "@/components/ProcessChecklist"
import { StatTile } from "@/components/StatTile"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Skeleton } from "@/components/ui/skeleton"
import { cn } from "@/lib/utils"
import { useSession } from "@/stores/session"

const SEVERITY_ORDER: Record<Severity, number> = { critical: 0, warning: 1, info: 2 }

const SEVERITY_STYLE: Record<Severity, { className: string; icon: typeof InfoIcon }> = {
  critical: { className: "text-destructive", icon: OctagonAlertIcon },
  warning: { className: "text-warning", icon: AlertTriangleIcon },
  info: { className: "text-muted-foreground", icon: InfoIcon },
}

const requiresTarget = (p: { requires_target: boolean }) => p.requires_target

/** `binary_classification` -> `Binary classification`. */
const problemLabel = (t: ProblemType) => humanize(t)

/** Stat-tile text for a profile number that may be missing or non-numeric (dates, strings). */
function formatStat(v: unknown): string {
  if (typeof v !== "number" || !Number.isFinite(v)) return "—"
  return v.toLocaleString("en-US", { maximumFractionDigits: 4 })
}

function classBalanceSpec(counts: Record<string, number>): Spec {
  const classes = Object.keys(counts)
  return {
    data: { values: classes.map((c) => ({ class: c, count: counts[c] })) },
    width: "container",
    height: 160,
    mark: "bar",
    encoding: {
      x: { field: "class", type: "nominal", sort: classes, title: null, axis: { labelAngle: 0 } },
      y: { field: "count", type: "quantitative", title: null },
      tooltip: [
        { field: "class", type: "nominal", title: "Class" },
        { field: "count", type: "quantitative", title: "Count", format: "," },
      ],
    },
  }
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section aria-label={title} className="flex flex-col gap-3">
      <h2 className="text-sm font-medium text-foreground">{title}</h2>
      {children}
    </section>
  )
}

interface CandidatesProps {
  candidates: TargetCandidate[] | null
  selected: string | null
  onSelect: (column: string) => void
}

function Candidates({ candidates, selected, onSelect }: CandidatesProps) {
  if (!candidates) return <Skeleton className="h-24" />
  if (candidates.length === 0) return <p className="text-sm text-muted-foreground">No likely targets found. Pick a column below.</p>
  return (
    <div role="radiogroup" aria-label="Target candidates" className="flex flex-col gap-1.5">
      {candidates.map((c) => (
        <button
          key={c.column}
          type="button"
          role="radio"
          aria-checked={c.column === selected}
          onClick={() => onSelect(c.column)}
          className={cn(
            "flex items-start gap-3 rounded-lg border px-3 py-2 text-left text-sm transition-colors hover:bg-muted/50",
            c.column === selected && "border-primary bg-muted/50",
          )}
        >
          <span className="num min-w-0 flex-1 truncate font-medium text-foreground">{c.column}</span>
          <span className="flex-[2] text-xs text-muted-foreground">{c.reasons.join("; ")}</span>
          <span className="num text-xs text-foreground">{c.score.toFixed(2)}</span>
        </button>
      ))}
    </div>
  )
}

function ClassBalance({ confirmed }: { confirmed: TargetConfirmed }) {
  const counts = confirmed.class_counts
  const spec = useMemo(() => (counts ? classBalanceSpec(counts) : null), [counts])
  if (!spec) return null
  const minority = confirmed.health.minority_ratio
  return (
    <Section title="Class balance">
      <VegaChart spec={spec} />
      {minority !== undefined && (
        <p className="text-xs text-muted-foreground">
          Minority class: <span className="num text-foreground">{(minority * 100).toFixed(1)}%</span> of rows
        </p>
      )}
    </Section>
  )
}

function Health({ confirmed }: { confirmed: TargetConfirmed }) {
  const { flags, recommendations } = confirmed.health
  const sorted = [...flags].sort((a, b) => SEVERITY_ORDER[a.severity] - SEVERITY_ORDER[b.severity])
  return (
    <Section title="Target health">
      {sorted.length === 0 ? (
        <p className="text-sm text-muted-foreground">No target health issues found.</p>
      ) : (
        <ul aria-label="Target health flags" className="flex flex-col gap-1.5">
          {sorted.map((f, i) => {
            const { className, icon: Icon } = SEVERITY_STYLE[f.severity]
            return (
              <li key={`${f.code}-${i}`} className={cn("flex items-start gap-2 text-sm", className)}>
                <Icon className="mt-0.5 size-4 shrink-0" aria-hidden />
                <span>{f.detail}</span>
              </li>
            )
          })}
        </ul>
      )}
      {recommendations.length > 0 && (
        <ul aria-label="Recommendations" className="list-disc pl-5 text-sm text-foreground">
          {recommendations.map((r) => (
            <li key={r}>{r}</li>
          ))}
        </ul>
      )}
    </Section>
  )
}

function RegressionStats({ column }: { column: ColumnProfile | undefined }) {
  return (
    <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
      <StatTile label="Min" value={formatStat(column?.min_val)} />
      <StatTile label="Max" value={formatStat(column?.max_val)} />
      <StatTile label="Mean" value={formatStat(column?.mean)} />
      <StatTile label="Std" value={formatStat(column?.std)} />
    </div>
  )
}

export function TargetTab() {
  const sid = useSession((s) => s.sid)
  const generation = useSession((s) => s.generation)
  const profile = useSession((s) => s.profile)
  const targetInfo = useSession((s) => s.targetInfo)
  const [candidates, setCandidates] = useState<TargetCandidate[] | null>(null)
  const [selected, setSelected] = useState<string | null>(profile?.target.column ?? null)
  const [busy, setBusy] = useState(false)

  const confirmedColumn = profile?.target.confirmed_by_user ? profile.target.column : null

  useEffect(() => {
    if (!sid) return
    let cancelled = false
    api.getCandidates(sid).then(
      (list) => !cancelled && setCandidates(list),
      (e: unknown) => {
        if (cancelled) return
        setCandidates([])
        toast.error(e instanceof Error ? e.message : "Could not load target candidates")
      },
    )
    return () => {
      cancelled = true
    }
  }, [sid, generation])

  /** Confirm `column`; an answer for a dataset that has since been replaced is dropped. */
  async function confirm(column: string, quiet = false) {
    const { sid: current, generation: started } = useSession.getState()
    if (!current) return
    const stale = () => useSession.getState().generation !== started
    setBusy(true)
    try {
      const confirmed = await api.confirmTarget(current, column)
      if (!stale()) useSession.getState().setTarget(confirmed)
    } catch (e) {
      if (!quiet && !stale()) toast.error(e instanceof Error ? e.message : "Could not confirm target")
    } finally {
      setBusy(false)
    }
  }

  // After a reload the profile knows the target but the store has no audit details yet.
  useEffect(() => {
    if (confirmedColumn && useSession.getState().targetInfo?.column !== confirmedColumn) {
      void confirm(confirmedColumn, true)
    }
  }, [sid, generation, confirmedColumn])

  if (!profile) return null

  const result = targetInfo && targetInfo.column === confirmedColumn ? targetInfo : null
  const columns = profile.columns.map((c) => c.name)

  return (
    <div className="flex flex-col gap-8 text-foreground">
      <Section title="Target column">
        <Candidates candidates={candidates} selected={selected} onSelect={setSelected} />
        <div className="flex flex-wrap items-center gap-3">
          <Select value={selected ?? ""} onValueChange={setSelected}>
            <SelectTrigger size="sm" aria-label="Target column" className="num w-56">
              <SelectValue placeholder="Or pick any column" />
            </SelectTrigger>
            <SelectContent>
              {columns.map((name) => (
                <SelectItem key={name} value={name} className="num">
                  {name}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <Button size="sm" disabled={!selected || busy} onClick={() => selected && void confirm(selected)}>
            {busy && <Loader2Icon className="animate-spin" />}
            Confirm target
          </Button>
        </div>
      </Section>

      {result && (
        <>
          <div className="flex items-center gap-2 text-sm">
            <span className="text-muted-foreground">Confirmed target</span>
            <span className="num font-medium">{result.column}</span>
            <Badge variant="secondary">{problemLabel(result.problem_type)}</Badge>
          </div>
          {result.problem_type === "regression" ? (
            <RegressionStats column={profile.columns.find((c) => c.name === result.column)} />
          ) : (
            <ClassBalance confirmed={result} />
          )}
          <Health confirmed={result} />
        </>
      )}

      <Section title="Target analyses">
        <ProcessChecklist filter={requiresTarget} />
      </Section>
    </div>
  )
}
