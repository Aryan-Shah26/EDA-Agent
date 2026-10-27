/**
 * `nullity_matrix`: sampled rows on x, columns on y, missing cells highlighted in
 * amber (missingno-style). `data[column]` is a 0/1 array per column over `rows`
 * sampled rows. Sent wide and folded in the spec so column names go through
 * `safeField`. Capped at 40 columns.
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
const STATE = "__state"
const ROW_HEIGHT = 18
const NO_DATA: Record<string, number[]> = {}

export function buildNullMatrixSpec(data: Record<string, number[]>): Spec {
  const { shown } = capColumns(Object.keys(data), MAX_MATRIX_COLUMNS)
  const nRows = Math.max(0, ...shown.map((name) => data[name].length))
  const values = Array.from({ length: nRows }, (_, i) => {
    const row: Record<string, unknown> = { [ROW]: i }
    for (const name of shown) row[name] = data[name][i] ?? 0
    return row
  })
  return {
    data: { values },
    transform: [
      { fold: shown.map(safeField), as: [COL, VAL] },
      { calculate: `datum["${VAL}"] ? "missing" : "present"`, as: STATE },
    ],
    width: "container",
    height: { step: ROW_HEIGHT },
    mark: "rect",
    encoding: {
      x: { field: ROW, type: "ordinal", axis: null },
      y: { field: COL, type: "nominal", sort: shown, title: null, axis: { labelLimit: 140 } },
      color: {
        field: STATE,
        type: "nominal",
        scale: { domain: ["present", "missing"], range: [palette.neutral, palette.warning] },
        legend: { orient: "top", title: null, symbolType: "square" },
      },
    },
  }
}

export function NullMatrix({ result }: { result: ProcessResult }) {
  const data = (result.data ?? NO_DATA) as Record<string, number[]>
  const spec = useMemo(() => buildNullMatrixSpec(data), [data])
  const names = Object.keys(data)
  if (names.length === 0) return <p className="text-sm text-muted-foreground">No data.</p>
  return (
    <div>
      <CapNote shown={Math.min(names.length, MAX_MATRIX_COLUMNS)} total={names.length} />
      {typeof result.rows === "number" && (
        <p className="num mb-2 text-xs text-muted-foreground">
          Missing values (amber) across {result.rows.toLocaleString("en-US")} sampled rows.
        </p>
      )}
      <VegaChart spec={spec} />
    </div>
  )
}
