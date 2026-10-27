/**
 * Helpers for building Vega-Lite specs from arbitrary dataset column names.
 *
 * Column names come from user data, so they can contain `.`, `[`, `]` or `\`,
 * which Vega-Lite field strings treat as nested access ("price.usd" would mean
 * `datum.price.usd`). `safeField` escapes them so a name always addresses one
 * flat key.
 */

/** Escape `.`, `[`, `]` and `\` with a backslash for use as a Vega-Lite field reference. */
export function safeField(name: string): string {
  return name.replace(/[.[\]\\]/g, "\\$&")
}

/** First `max` items plus the original count, so renderers can say "Showing N of M". */
export function capColumns<T>(items: T[], max: number): { shown: T[]; total: number } {
  return { shown: items.slice(0, max), total: items.length }
}

/** `null_pct` -> `Null Pct`: the Title Case headers the Streamlit UI used. */
export function humanize(name: string): string {
  return name.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase())
}

/** Caps from the review focus: wide matrices and chart grids stay readable and cheap. */
export const MAX_MATRIX_COLUMNS = 40
export const MAX_CHARTS = 24
