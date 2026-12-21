/**
 * Sortable read-only table on TanStack Table v9, shared by result cards (Task 14)
 * and the Overview tab (Tasks 15-18).
 *
 * Rows are plain objects. By default the columns are the union of the row keys with
 * sentence-case headers; pass `columns` to choose, order, rename or custom-render them.
 * Cells default to: numbers in tabular mono (right-aligned, up to 4 decimals),
 * null as a muted dash, nested objects as compact JSON. Click a header to sort
 * (asc -> desc -> off); missing values always sort last.
 */
import { useMemo, type ReactNode } from "react"
import {
  createColumnHelper,
  createSortedRowModel,
  rowSortingFeature,
  sortFn_basic,
  tableFeatures,
  useTable,
} from "@tanstack/react-table"
import { ArrowDownIcon, ArrowUpDownIcon, ArrowUpIcon } from "lucide-react"
import { humanize } from "@/charts/fields"
import { cn } from "@/lib/utils"

export type Row = Record<string, unknown>

export interface DataTableColumn {
  key: string
  header?: string
  align?: "left" | "right"
  render?: (value: unknown, row: Row) => ReactNode
}

export interface DataTableProps {
  rows: Row[]
  columns?: DataTableColumn[]
  className?: string
}

const features = tableFeatures({
  rowSortingFeature,
  sortedRowModel: createSortedRowModel(),
})
const helper = createColumnHelper<typeof features, Row>()

const MAX_JSON_CHARS = 80

/** Plain-text form of a cell value, shared with the CSV export. */
export function cellText(value: unknown): string {
  if (value == null) return ""
  if (typeof value === "object") return JSON.stringify(value)
  return String(value)
}

export function formatCell(value: unknown): ReactNode {
  if (value == null) return <span className="text-muted-foreground">—</span>
  if (typeof value === "number") return value.toLocaleString("en-US", { maximumFractionDigits: 4 })
  if (typeof value === "object") {
    const text = JSON.stringify(value)
    const short = text.length > MAX_JSON_CHARS ? `${text.slice(0, MAX_JSON_CHARS)}…` : text
    return (
      <span className="num text-xs text-muted-foreground" title={text}>
        {short}
      </span>
    )
  }
  return String(value)
}

export function DataTable({ rows, columns, className }: DataTableProps) {
  const defs = useMemo<DataTableColumn[]>(
    () => columns ?? [...new Set(rows.flatMap((r) => Object.keys(r)))].map((key) => ({ key })),
    [columns, rows],
  )

  const tableColumns = useMemo(
    () =>
      defs.map((def) => {
        const numeric = rows.every((r) => r[def.key] == null || typeof r[def.key] === "number")
        const right = def.align ? def.align === "right" : numeric
        return helper.accessor((row) => (row[def.key] == null ? undefined : row[def.key]), {
          id: def.key,
          header: def.header ?? humanize(def.key),
          sortFn: sortFn_basic,
          sortUndefined: "last",
          sortDescFirst: false,
          meta: { right },
          cell: (ctx) => (def.render ? def.render(ctx.getValue(), ctx.row.original) : formatCell(ctx.getValue())),
        })
      }),
    [defs, rows],
  )

  const table = useTable({ features, columns: tableColumns, data: rows })

  return (
    <div className={cn("max-h-96 overflow-auto rounded-md border", className)}>
      <table className="w-full border-collapse text-sm">
        <thead className="sticky top-0 bg-card">
          {table.getHeaderGroups().map((group) => (
            <tr key={group.id} className="border-b">
              {group.headers.map((header) => {
                const sorted = header.column.getIsSorted()
                const right = (header.column.columnDef.meta as { right: boolean }).right
                return (
                  <th
                    key={header.id}
                    aria-sort={sorted === "asc" ? "ascending" : sorted === "desc" ? "descending" : "none"}
                    className={cn("px-3 py-2 font-medium whitespace-nowrap text-muted-foreground", right && "text-right")}
                  >
                    <button
                      type="button"
                      onClick={header.column.getToggleSortingHandler()}
                      className={cn("inline-flex items-center gap-1 hover:text-foreground", right && "flex-row-reverse")}
                    >
                      <table.FlexRender header={header} />
                      {sorted === "asc" ? (
                        <ArrowUpIcon className="size-3" />
                      ) : sorted === "desc" ? (
                        <ArrowDownIcon className="size-3" />
                      ) : (
                        <ArrowUpDownIcon className="size-3 opacity-30" />
                      )}
                    </button>
                  </th>
                )
              })}
            </tr>
          ))}
        </thead>
        <tbody>
          {table.getRowModel().rows.map((row) => (
            <tr key={row.id} className="border-b last:border-b-0 hover:bg-muted/40">
              {row.getAllCells().map((cell) => {
                const right = (cell.column.columnDef.meta as { right: boolean }).right
                return (
                  <td key={cell.id} className={cn("px-3 py-1.5 align-top", right && "num text-right")}>
                    <table.FlexRender cell={cell} />
                  </td>
                )
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
