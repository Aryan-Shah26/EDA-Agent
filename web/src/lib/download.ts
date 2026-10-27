/**
 * Client-side exports for result cards: CSV for tabular results, PNG for charts.
 *
 * PNGs are composed from the live Vega views with `toCanvas` onto the card colour
 * rather than taken from `toImageURL` directly: charts render with a transparent
 * background and light axis text, which is unreadable when the exported file is
 * opened on white, and a small-multiples card holds many views that should land in
 * one image.
 */
import type { View } from "vega"
import type { ProcessResult } from "@/api/types"
import { cellText } from "@/components/DataTable"
import { palette } from "@/charts/theme"

const CHART_TYPES = new Set(["heatmap", "multi_chart", "multi_chart_grouped", "altair_boxplots", "null_matrix"])

type Row = Record<string, unknown>

/** Rows that make up the result's table, if it has one (`table` data, AutoML leaderboard). */
export function tableRows(result: ProcessResult): Row[] | null {
  const rows = result.type === "automl_results" ? result.leaderboard : result.type === "table" ? result.data : null
  return Array.isArray(rows) && rows.length > 0 ? (rows as Row[]) : null
}

/** Which download the card offers: PNG for charts, CSV for tables, nothing otherwise. */
export function downloadKind(result: ProcessResult): "png" | "csv" | null {
  if (CHART_TYPES.has(result.type)) return "png"
  return tableRows(result) ? "csv" : null
}

const csvField = (text: string) => (/[",\r\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text)

export function toCsv(rows: Row[]): string {
  const keys = [...new Set(rows.flatMap((r) => Object.keys(r)))]
  const lines = rows.map((r) => keys.map((k) => csvField(cellText(r[k]))).join(","))
  return [keys.map(csvField).join(","), ...lines].join("\n")
}

export function fileSlug(title: string): string {
  return title.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "") || "result"
}

function save(href: string, filename: string) {
  const a = document.createElement("a")
  a.href = href
  a.download = filename
  document.body.appendChild(a)
  a.click()
  a.remove()
}

export function downloadCsv(rows: Row[], filename: string) {
  const url = URL.createObjectURL(new Blob([toCsv(rows)], { type: "text/csv;charset=utf-8" }))
  save(url, filename)
  URL.revokeObjectURL(url)
}

const PNG_SCALE = 2
const PNG_COLUMNS = 3
const PNG_GAP = 24

/** Lay the views out in a grid (document order) on a card-coloured canvas; returns a PNG data URL. */
export async function composePng(views: View[]): Promise<string> {
  const ordered = [...views].sort((a, b) => {
    const [ea, eb] = [a.container(), b.container()]
    return ea && eb && ea.compareDocumentPosition(eb) & Node.DOCUMENT_POSITION_FOLLOWING ? -1 : 1
  })
  const canvases = await Promise.all(ordered.map((v) => v.toCanvas(PNG_SCALE)))
  const cols = Math.min(PNG_COLUMNS, canvases.length)
  const rows = Math.ceil(canvases.length / cols)
  const cellW = Math.max(...canvases.map((c) => c.width))
  const cellH = Math.max(...canvases.map((c) => c.height))
  const out = document.createElement("canvas")
  out.width = cols * cellW + (cols + 1) * PNG_GAP
  out.height = rows * cellH + (rows + 1) * PNG_GAP
  const ctx = out.getContext("2d")
  if (!ctx) throw new Error("Canvas is not available")
  ctx.fillStyle = palette.card
  ctx.fillRect(0, 0, out.width, out.height)
  canvases.forEach((c, i) => {
    ctx.drawImage(c, PNG_GAP + (i % cols) * (cellW + PNG_GAP), PNG_GAP + Math.floor(i / cols) * (cellH + PNG_GAP))
  })
  return out.toDataURL("image/png")
}

export function downloadPng(dataUrl: string, filename: string) {
  save(dataUrl, filename)
}
