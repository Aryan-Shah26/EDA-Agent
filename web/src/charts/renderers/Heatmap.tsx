/**
 * Correlation-style heatmap: a square `matrix` over `columns`, drawn as a Vega-Lite
 * `rect` layer on a diverging scale fixed to -1..1 (violet negative, emerald
 * positive). Rows are sent wide (one key per column name) and folded in the spec,
 * so every column name is referenced as a `safeField`. Undefined cells (null, e.g.
 * a constant column) are filtered out and render blank. Capped at 40 columns.
 */
import { useMemo } from "react"
import type { ProcessResult } from "@/api/types"
import { capColumns, MAX_MATRIX_COLUMNS, safeField } from "@/charts/fields"
import { palette } from "@/charts/theme"
import { VegaChart, type Spec } from "@/charts/VegaChart"
import { CapNote } from "@/charts/renderers/CapNote"

const ROW = "__row"
const COL = "__col"
const VAL = "__value"
const CELL = 28
const NO_COLUMNS: string[] = []
const NO_MATRIX: (number | null)[][] = []
const LABEL_CELLS_MAX = 12

export function buildHeatmapSpec(columns: string[], matrix: (number | null)[][]): Spec {
  const { shown } = capColumns(columns, MAX_MATRIX_COLUMNS)
  const values = shown.map((name, i) => {
    const row: Record<string, unknown> = { [ROW]: name }
    shown.forEach((other, j) => (row[other] = matrix[i]?.[j] ?? null))
    return row
  })
  const position = { type: "nominal", sort: shown, title: null }
  const rect = {
    mark: { type: "rect", tooltip: true },
    encoding: {
      x: { field: COL, ...position, axis: { labelAngle: -45, labelLimit: 140 } },
      y: { field: ROW, ...position, axis: { labelLimit: 140 } },
      color: {
        field: VAL,
        type: "quantitative",
        scale: { domain: [-1, 0, 1], range: [palette.series2, palette.neutral, palette.accent] },
        legend: { title: null, format: ".1f" },
      },
    },
  }
  const text = {
    mark: { type: "text", fontSize: 9, font: "JetBrains Mono, monospace" },
    encoding: {
      x: { field: COL, ...position },
      y: { field: ROW, ...position },
      text: { field: VAL, type: "quantitative", format: ".2f" },
      color: { condition: { test: `abs(datum["${VAL}"]) > 0.6`, value: palette.card }, value: palette.text },
    },
  }
  return {
    data: { values },
    transform: [{ fold: shown.map(safeField), as: [COL, VAL] }, { filter: `datum["${VAL}"] != null` }],
    width: { step: CELL },
    height: { step: CELL },
    layer: shown.length <= LABEL_CELLS_MAX ? [rect, text] : [rect],
  }
}

export function Heatmap({ result }: { result: ProcessResult }) {
  const columns = (result.columns ?? NO_COLUMNS) as string[]
  const matrix = (result.matrix ?? NO_MATRIX) as (number | null)[][]
  const spec = useMemo(() => buildHeatmapSpec(columns, matrix), [columns, matrix])
  if (columns.length === 0) return <p className="text-sm text-muted-foreground">No data.</p>
  return (
    <div className="overflow-x-auto">
      <CapNote shown={Math.min(columns.length, MAX_MATRIX_COLUMNS)} total={columns.length} />
      <VegaChart spec={spec} />
    </div>
  )
}
