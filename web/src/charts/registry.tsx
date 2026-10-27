/**
 * Maps a result's declared `type` to its renderer (spec §5.3). Anything unknown,
 * including `sandbox_result`, falls back to the JSON viewer. `Object.hasOwn` keeps
 * inherited keys like "constructor" from being mistaken for a renderer.
 */
import type { ComponentType } from "react"
import type { ProcessResult } from "@/api/types"
import { AutomlResult } from "@/charts/renderers/AutomlResult"
import { BoxPlots } from "@/charts/renderers/BoxPlots"
import { GroupedHistograms } from "@/charts/renderers/GroupedHistograms"
import { Heatmap } from "@/charts/renderers/Heatmap"
import { JsonResult } from "@/charts/renderers/JsonResult"
import { MultiChart } from "@/charts/renderers/MultiChart"
import { NullMatrix } from "@/charts/renderers/NullMatrix"
import { TableResult } from "@/charts/renderers/TableResult"
import { TextResult } from "@/charts/renderers/TextResult"

type Renderer = ComponentType<{ result: ProcessResult }>

const RENDERERS: Record<string, Renderer> = {
  heatmap: Heatmap,
  multi_chart: MultiChart,
  multi_chart_grouped: GroupedHistograms,
  altair_boxplots: BoxPlots,
  null_matrix: NullMatrix,
  table: TableResult,
  automl_results: AutomlResult,
  text: TextResult,
}

export function rendererFor(type: string): Renderer {
  return Object.hasOwn(RENDERERS, type) ? RENDERERS[type] : JsonResult
}
