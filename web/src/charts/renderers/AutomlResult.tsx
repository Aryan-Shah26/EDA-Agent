/**
 * `automl_results`: leaderboard table (`Model` plus metric columns, shown to four
 * decimals) and a horizontal feature-importance bar chart, most important first.
 */
import { useMemo } from "react"
import type { ProcessResult } from "@/api/types"
import { DataTable, type Row } from "@/components/DataTable"
import { VegaChart, type Spec } from "@/charts/VegaChart"

const NO_IMPORTANCE: Importance[] = []

interface Importance {
  Feature: string
  Importance: number
}

export function importanceSpec(items: Importance[]): Spec {
  const sorted = [...items].sort((a, b) => b.Importance - a.Importance)
  return {
    data: { values: sorted.map((i) => ({ feature: i.Feature, importance: i.Importance })) },
    width: "container",
    height: { step: 20 },
    mark: "bar",
    encoding: {
      y: { field: "feature", type: "nominal", sort: null, title: null, axis: { labelLimit: 160 } },
      x: { field: "importance", type: "quantitative", title: "Importance" },
      tooltip: [
        { field: "feature", type: "nominal", title: "Feature" },
        { field: "importance", type: "quantitative", title: "Importance", format: ".4f" },
      ],
    },
  }
}

export function AutomlResult({ result }: { result: ProcessResult }) {
  const leaderboard = (result.leaderboard ?? []) as Row[]
  const importance = (result.feature_importance ?? NO_IMPORTANCE) as Importance[]
  const spec = useMemo(() => importanceSpec(importance), [importance])

  return (
    <div className="space-y-5">
      <section>
        <h4 className="mb-2 text-sm font-medium">
          Model leaderboard{typeof result.task === "string" && ` (${result.task})`}
        </h4>
        {leaderboard.length > 0 ? (
          <DataTable rows={leaderboard} />
        ) : (
          <p className="text-sm text-muted-foreground">No models were trained.</p>
        )}
      </section>
      {importance.length > 0 && (
        <section>
          <h4 className="mb-1 text-sm font-medium">Feature importance</h4>
          <p className="mb-2 text-xs text-muted-foreground">From the random forest model.</p>
          <VegaChart spec={spec} />
        </section>
      )}
    </div>
  )
}
