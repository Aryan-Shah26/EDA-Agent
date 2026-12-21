/**
 * Shared Vega config (spec §5.4): transparent background, the dark palette,
 * JetBrains Mono for axis/legend labels (numbers) and Inter for titles. Passed to
 * every `vega-embed` call so individual specs never repeat styling.
 */
import type { Config } from "vega-lite"

export const palette = {
  card: "#161a22",
  border: "#262a35",
  text: "#e6e8ee",
  muted: "#8b93a7",
  accent: "#34d399",
  series2: "#a78bfa",
  danger: "#f87171",
  warning: "#fbbf24",
  /** Neutral mid-point for diverging/sequential scales (the secondary surface tint). */
  neutral: "#1d222c",
} as const

const MONO = "JetBrains Mono, ui-monospace, Consolas, monospace"
const SANS = "Inter, ui-sans-serif, system-ui, sans-serif"

/** Categorical series colours, in order: emerald, violet, amber, red, grey. */
export const categoryRange = [palette.accent, palette.series2, palette.warning, palette.danger, palette.muted]

export const vegaConfig: Config = {
  background: "transparent",
  font: SANS,
  view: { stroke: null },
  range: { category: categoryRange },
  mark: { color: palette.accent },
  axis: {
    labelFont: MONO,
    labelFontSize: 10,
    labelColor: palette.muted,
    titleFont: SANS,
    titleColor: palette.muted,
    titleFontWeight: 500,
    gridColor: palette.border,
    domainColor: palette.border,
    tickColor: palette.border,
  },
  legend: {
    labelFont: MONO,
    labelColor: palette.muted,
    titleFont: SANS,
    titleColor: palette.muted,
  },
  title: { font: SANS, color: palette.text, fontSize: 12, fontWeight: 500 },
  header: { labelFont: MONO, labelColor: palette.muted, titleFont: SANS, titleColor: palette.muted },
  boxplot: {
    box: { fill: palette.accent, fillOpacity: 0.35, stroke: palette.accent },
    median: { stroke: palette.text },
    rule: { stroke: palette.muted },
    outliers: { color: palette.series2, size: 12 },
  },
}
