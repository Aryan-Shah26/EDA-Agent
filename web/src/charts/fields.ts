/**
 * Helpers for building Vega-Lite specs from arbitrary dataset column names.
 *
 * Column names come from user data, so they can contain `.`, `[`, `]` or `\`,
 * which Vega-Lite field strings treat as nested access ("price.usd" would mean
 * `datum.price.usd`). `safeField` escapes them so a name always addresses one
 * flat key.
 */

/**
 * Escape `.`, `[`, `]`, `\`, `"` and `'` with a backslash for use as a Vega-Lite field reference.
 * Quotes matter too: Vega parses field strings as access paths, and an unescaped quote
 * starts a quoted segment ("Access path missing closing quote").
 */
export function safeField(name: string): string {
  return name.replace(/[.[\]\\"']/g, "\\$&")
}

/** First `max` items plus the original count, so renderers can say "Showing N of M". */
export function capColumns<T>(items: T[], max: number): { shown: T[]; total: number } {
  return { shown: items.slice(0, max), total: items.length }
}

/**
 * `null_pct` -> `Null pct`: header from a snake_case name. Only underscores and the
 * first letter change, so acronyms and existing capitals survive (`MAE`, `F1-Score`).
 */
export function humanize(name: string): string {
  const spaced = name.replace(/_/g, " ").trim()
  return spaced.charAt(0).toUpperCase() + spaced.slice(1)
}

/** Caps from the review focus: wide matrices and chart grids stay readable and cheap. */
export const MAX_MATRIX_COLUMNS = 40
export const MAX_CHARTS = 24
