/**
 * One card for every process or tool result (spec §5.3).
 *
 * Header: title, cost badge, optional extra badge and duration (`num`). Body:
 * `rendererFor(result.type)` inside a per-card error boundary, with a muted `note`
 * caption above it. Actions: expand (dialog), copy JSON, and a download whose
 * format depends on the result (PNG for charts, CSV for tables). Charts register
 * their live Vega views with the card through `ChartViewsContext` so PNG export can
 * read them. A `{ error }` result (no `type`) renders the message instead, and a
 * `null` result (a tool call still running, or rejected) renders the header alone.
 * `children` go in a footer under the body (the Agent feed's arguments and summary).
 */
import { createElement, useId, useMemo, useRef, useState } from "react"
import type { View } from "vega"
import { DownloadIcon, Maximize2Icon, CopyIcon } from "lucide-react"
import { toast } from "sonner"
import type { ProcessCost, ProcessResult } from "@/api/types"
import { rendererFor } from "@/charts/registry"
import { ChartViewsContext, type ChartViews } from "@/charts/VegaChart"
import { CardErrorBoundary, copyJson } from "@/components/CardErrorBoundary"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog"
import { composePng, downloadCsv, downloadKind, downloadPng, fileSlug, tableRows } from "@/lib/download"
import { cn } from "@/lib/utils"

export interface ResultCardProps {
  title: string
  result: ProcessResult | { error: string } | null
  cost?: ProcessCost
  durationMs?: number
  badge?: string
  highlighted?: boolean
  id?: string
  children?: React.ReactNode
}

export const COST_BADGE: Record<ProcessCost, { label: string; className: string }> = {
  free: { label: "Free", className: "text-success border-success/30" },
  llm: { label: "LLM", className: "text-series-2 border-series-2/30" },
  network: { label: "Network", className: "text-warning border-warning/30" },
}

export function formatDuration(ms: number): string {
  return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`
}

function isProcessResult(result: ResultCardProps["result"]): result is ProcessResult {
  return typeof (result as ProcessResult | null)?.type === "string"
}

function Pill({ className, children }: { className?: string; children: React.ReactNode }) {
  return <span className={cn("rounded-full border px-2 py-0.5 text-xs", className)}>{children}</span>
}

function Body({ result }: { result: ProcessResult }) {
  return (
    <CardErrorBoundary result={result}>
      {result.note && <p className="mb-3 text-sm text-muted-foreground">{result.note}</p>}
      {createElement(rendererFor(result.type), { result })}
    </CardErrorBoundary>
  )
}

export function ResultCard({ title, result, cost, durationMs, badge, highlighted, id, children }: ResultCardProps) {
  const [expanded, setExpanded] = useState(false)
  const views = useRef(new Map<string, View>())
  const registry = useMemo<ChartViews>(
    () => ({
      register(key, view) {
        views.current.set(key, view)
        return () => void views.current.delete(key)
      },
    }),
    [],
  )
  const titleId = useId()
  const ok = isProcessResult(result)
  const kind = ok ? downloadKind(result) : null

  async function download() {
    if (!ok) return
    const name = fileSlug(title)
    if (kind === "csv") {
      const rows = tableRows(result)
      if (rows) downloadCsv(rows, `${name}.csv`)
    } else if (kind === "png") {
      if (views.current.size === 0) return void toast.info("The chart is still loading")
      try {
        downloadPng(await composePng([...views.current.values()]), `${name}.png`)
      } catch {
        toast.error("Couldn't export the chart")
      }
    }
  }

  return (
    <section
      id={id}
      aria-labelledby={titleId}
      className={cn("rounded-xl border bg-card text-card-foreground", highlighted && "ring-1 ring-primary")}
    >
      <header className="flex flex-wrap items-center gap-2 border-b px-4 py-2.5">
        <h3 id={titleId} className="mr-1 text-sm font-medium">
          {title}
        </h3>
        {cost && <Pill className={COST_BADGE[cost].className}>{COST_BADGE[cost].label}</Pill>}
        {badge && <Pill className="text-muted-foreground">{badge}</Pill>}
        {durationMs !== undefined && <span className="num text-xs text-muted-foreground">{formatDuration(durationMs)}</span>}
        {ok && (
          <div className="ml-auto flex items-center gap-0.5">
            <Button variant="ghost" size="icon-sm" aria-label="Expand" onClick={() => setExpanded(true)}>
              <Maximize2Icon />
            </Button>
            <Button variant="ghost" size="icon-sm" aria-label="Copy JSON" onClick={() => void copyJson(result)}>
              <CopyIcon />
            </Button>
            {kind && (
              <Button
                variant="ghost"
                size="icon-sm"
                aria-label={kind === "png" ? "Download PNG" : "Download CSV"}
                onClick={() => void download()}
              >
                <DownloadIcon />
              </Button>
            )}
          </div>
        )}
      </header>
      {result && (
        <div className="p-4">
          {ok ? (
            <ChartViewsContext.Provider value={registry}>
              <Body result={result} />
            </ChartViewsContext.Provider>
          ) : (
            <p className="text-sm text-destructive">{result.error}</p>
          )}
        </div>
      )}
      {children && <footer className={cn("px-4 py-2.5", result && "border-t")}>{children}</footer>}
      {ok && (
        <Dialog open={expanded} onOpenChange={setExpanded}>
          <DialogContent className="max-h-[90vh] w-[min(1200px,95vw)] max-w-none overflow-auto sm:max-w-none">
            <DialogTitle>{title}</DialogTitle>
            <DialogDescription className="sr-only">Expanded view of {title}</DialogDescription>
            {/* No registry here: the dialog copy must not join the card's PNG export. */}
            <ChartViewsContext.Provider value={null}>
              <Body result={result} />
            </ChartViewsContext.Provider>
          </DialogContent>
        </Dialog>
      )}
    </section>
  )
}
