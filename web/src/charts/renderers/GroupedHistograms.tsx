/**
 * `feature_vs_target_distributions`: per column, one histogram per target class
 * overlaid on shared bins (`bin_edges` are common to every class), with translucent
 * bars (`stack: null`) so the classes stay comparable. x is quantitative like
 * `MultiChart`. Capped at 24 charts.
 */
import { useMemo } from "react"
import type { ProcessResult } from "@/api/types"
import { capColumns, MAX_CHARTS } from "@/charts/fields"
import { VegaChart, type Spec } from "@/charts/VegaChart"
import { CapNote } from "@/charts/renderers/CapNote"
import { ChartGrid } from "@/charts/renderers/MultiChart"

interface Grouped {
  kind: "grouped_histogram"
  bin_edges: number[]
  class_counts: Record<string, number[]>
}

export function groupedSpec(chart: Grouped): Spec {
  const classes = Object.keys(chart.class_counts)
  const values = classes.flatMap((cls) =>
    chart.class_counts[cls].map((count, i) => ({
      x: chart.bin_edges[i],
      x2: chart.bin_edges[i + 1],
      class: cls,
      count,
    })),
  )
  return {
    data: { values },
    width: "container",
    height: 140,
    mark: { type: "bar", opacity: 0.6 },
    encoding: {
      x: { field: "x", type: "quantitative", scale: { zero: false }, title: null },
      x2: { field: "x2" },
      y: { field: "count", type: "quantitative", stack: null, title: null },
      color: {
        field: "class",
        type: "nominal",
        sort: classes,
        legend: { orient: "top", title: null, symbolType: "square" },
      },
      tooltip: [
        { field: "class", type: "nominal", title: "Class" },
        { field: "x", type: "quantitative", title: "From" },
        { field: "x2", type: "quantitative", title: "To" },
        { field: "count", type: "quantitative", title: "Count" },
      ],
    },
  }
}

function GroupedCell({ name, chart }: { name: string; chart: Grouped }) {
  const spec = useMemo(() => groupedSpec(chart), [chart])
  return (
    <figure className="min-w-0">
      <figcaption className="num mb-1 truncate text-xs text-muted-foreground" title={name}>
        {name}
      </figcaption>
      <VegaChart spec={spec} />
    </figure>
  )
}

export function GroupedHistograms({ result }: { result: ProcessResult }) {
  const entries = Object.entries((result.data ?? {}) as Record<string, Grouped>).filter(
    ([, chart]) => chart.kind === "grouped_histogram",
  )
  const { shown, total } = capColumns(entries, MAX_CHARTS)
  if (total === 0) return <p className="text-sm text-muted-foreground">No data.</p>
  return (
    <>
      <CapNote shown={shown.length} total={total} />
      <ChartGrid>
        {shown.map(([name, chart]) => (
          <GroupedCell key={name} name={name} chart={chart} />
        ))}
      </ChartGrid>
    </>
  )
}
