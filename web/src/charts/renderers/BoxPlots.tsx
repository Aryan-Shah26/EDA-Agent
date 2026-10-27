/**
 * `box_plots`: one horizontal Vega-Lite boxplot per numeric column from raw sample
 * values (`data[column]` is an array). Vega-Lite computes the quartiles and the
 * 1.5 x IQR whiskers; points beyond them are drawn as outliers. Null values
 * (missing cells) are dropped. Capped at 24 charts.
 */
import { useMemo } from "react"
import type { ProcessResult } from "@/api/types"
import { capColumns, MAX_CHARTS } from "@/charts/fields"
import { VegaChart, type Spec } from "@/charts/VegaChart"
import { CapNote } from "@/charts/renderers/CapNote"
import { ChartGrid } from "@/charts/renderers/MultiChart"

export function boxSpec(samples: (number | null)[]): Spec {
  return {
    data: { values: samples.filter((v) => v != null).map((value) => ({ value })) },
    width: "container",
    height: 70,
    mark: { type: "boxplot", extent: 1.5 },
    encoding: { x: { field: "value", type: "quantitative", scale: { zero: false }, title: null } },
  }
}

function BoxCell({ name, samples }: { name: string; samples: (number | null)[] }) {
  const spec = useMemo(() => boxSpec(samples), [samples])
  return (
    <figure className="min-w-0">
      <figcaption className="num mb-1 truncate text-xs text-muted-foreground" title={name}>
        {name}
      </figcaption>
      <VegaChart spec={spec} />
    </figure>
  )
}

export function BoxPlots({ result }: { result: ProcessResult }) {
  const entries = Object.entries((result.data ?? {}) as Record<string, (number | null)[]>)
  const { shown, total } = capColumns(entries, MAX_CHARTS)
  if (total === 0) return <p className="text-sm text-muted-foreground">No data.</p>
  return (
    <>
      <CapNote shown={shown.length} total={total} />
      <ChartGrid>
        {shown.map(([name, samples]) => (
          <BoxCell key={name} name={name} samples={samples} />
        ))}
      </ChartGrid>
    </>
  )
}
