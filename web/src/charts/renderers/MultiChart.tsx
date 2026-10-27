/**
 * Small multiples for `distribution_summary`-style results: one chart per column.
 *
 * Numeric columns arrive pre-binned (`counts` + `bin_edges`) and are drawn as bars
 * on a **quantitative** x-axis (`x` = left edge, `x2` = right edge), so unequal or
 * skewed bins keep their true widths instead of being flattened onto a category
 * axis. Categorical columns arrive as `labels` + `values` and are drawn as
 * horizontal bars in the order the backend sent them. Capped at 24 charts.
 */
import { useMemo } from "react"
import type { ProcessResult } from "@/api/types"
import { capColumns, MAX_CHARTS } from "@/charts/fields"
import { VegaChart, type Spec } from "@/charts/VegaChart"
import { CapNote } from "@/charts/renderers/CapNote"

type Chart =
  | { kind: "histogram"; counts: number[]; bin_edges: number[] }
  | { kind: "bar"; labels: (string | number)[]; values: number[] }

export function histogramSpec(counts: number[], edges: number[]): Spec {
  const values = counts.map((count, i) => ({ x: edges[i], x2: edges[i + 1], count }))
  return {
    data: { values },
    width: "container",
    height: 120,
    mark: "bar",
    encoding: {
      x: { field: "x", type: "quantitative", scale: { zero: false }, title: null },
      x2: { field: "x2" },
      y: { field: "count", type: "quantitative", title: null },
      tooltip: [
        { field: "x", type: "quantitative", title: "From" },
        { field: "x2", type: "quantitative", title: "To" },
        { field: "count", type: "quantitative", title: "Count" },
      ],
    },
  }
}

export function barSpec(labels: (string | number)[], counts: number[]): Spec {
  const values = labels.map((label, i) => ({ label: String(label), count: counts[i] }))
  return {
    data: { values },
    width: "container",
    height: { step: 18 },
    mark: "bar",
    encoding: {
      y: { field: "label", type: "nominal", sort: null, title: null, axis: { labelLimit: 120 } },
      x: { field: "count", type: "quantitative", title: null },
      tooltip: [
        { field: "label", type: "nominal", title: "Value" },
        { field: "count", type: "quantitative", title: "Count" },
      ],
    },
  }
}

function ChartCell({ name, chart }: { name: string; chart: Chart }) {
  const spec = useMemo(
    () =>
      chart.kind === "histogram" ? histogramSpec(chart.counts, chart.bin_edges) : barSpec(chart.labels, chart.values),
    [chart],
  )
  return (
    <figure className="min-w-0">
      <figcaption className="num mb-1 truncate text-xs text-muted-foreground" title={name}>
        {name}
      </figcaption>
      <VegaChart spec={spec} />
    </figure>
  )
}

/** Grid of per-column charts shared by `multi_chart` and (via `children`) its siblings. */
export function ChartGrid({ children }: { children: React.ReactNode }) {
  return <div className="grid grid-cols-[repeat(auto-fill,minmax(260px,1fr))] gap-x-4 gap-y-5">{children}</div>
}

export function MultiChart({ result }: { result: ProcessResult }) {
  const entries = Object.entries((result.data ?? {}) as Record<string, Chart>).filter(
    ([, chart]) => chart.kind === "histogram" || chart.kind === "bar",
  )
  const { shown, total } = capColumns(entries, MAX_CHARTS)
  if (total === 0) return <p className="text-sm text-muted-foreground">No data.</p>
  return (
    <>
      <CapNote shown={shown.length} total={total} />
      <ChartGrid>
        {shown.map(([name, chart]) => (
          <ChartCell key={name} name={name} chart={chart} />
        ))}
      </ChartGrid>
    </>
  )
}
