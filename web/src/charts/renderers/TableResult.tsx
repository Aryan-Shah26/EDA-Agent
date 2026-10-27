/**
 * `table` results: `data` is a list of row objects rendered with the shared
 * `DataTable`. Numeric columns whose name contains `pct`, `percent` or `ratio` are
 * fractions (0..1) and display as percentages. Results without `data` that carry an
 * outlier summary (`outlier_pct`, `top_contributing_columns`) render that instead.
 */
import { useMemo } from "react"
import type { ProcessResult } from "@/api/types"
import { DataTable, type DataTableColumn, type Row } from "@/components/DataTable"

const NO_ROWS: Row[] = []
const PERCENT_COLUMN = /pct|percent|ratio/i

const percent = (value: unknown) =>
  typeof value === "number" ? `${(value * 100).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}%` : null

export function tableColumns(rows: Row[]): DataTableColumn[] {
  const keys = [...new Set(rows.flatMap((r) => Object.keys(r)))]
  return keys.map((key) => {
    const isPercent =
      PERCENT_COLUMN.test(key) && rows.every((r) => r[key] == null || typeof r[key] === "number")
    return isPercent ? { key, align: "right", render: (v) => percent(v) ?? "—" } : { key }
  })
}

export function TableResult({ result }: { result: ProcessResult }) {
  const rows = (Array.isArray(result.data) ? result.data : NO_ROWS) as Row[]
  const columns = useMemo(() => tableColumns(rows), [rows])

  if (rows.length > 0) return <DataTable rows={rows} columns={columns} />

  if (typeof result.outlier_pct === "number") {
    const contributors = (result.top_contributing_columns ?? []) as Row[]
    return (
      <div className="space-y-3">
        <p className="text-sm">
          <span className="num text-2xl font-semibold">{percent(result.outlier_pct)}</span>{" "}
          <span className="text-muted-foreground">
            outlier rate ({String(result.outlier_count ?? 0)} rows flagged)
          </span>
        </p>
        {contributors.length > 0 && <DataTable rows={contributors} />}
      </div>
    )
  }
  return result.note ? null : <p className="text-sm text-muted-foreground">No data.</p>
}
