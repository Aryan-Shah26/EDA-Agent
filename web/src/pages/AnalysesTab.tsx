/**
 * Analyses tab (spec §5.2): one checklist covering statistics, visualizations and
 * cleaning/feature suggestions, narrowed by a segmented control over the process
 * `category`. Target-dependent processes belong to the Target tab and are excluded.
 */
import { useState } from "react"
import { ProcessChecklist } from "@/components/ProcessChecklist"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"

const SEGMENTS = [
  { category: "statistic", label: "Statistics" },
  { category: "visualization", label: "Visuals" },
  { category: "model_suggestion", label: "Cleaning and features" },
] as const

type Category = (typeof SEGMENTS)[number]["category"]

export function AnalysesTab() {
  const [category, setCategory] = useState<Category>("statistic")

  return (
    <div className="flex flex-col gap-4">
      <ToggleGroup
        type="single"
        variant="outline"
        value={category}
        // Radix reports "" when the active item is clicked again; keep one segment selected.
        onValueChange={(v) => v && setCategory(v as Category)}
        aria-label="Analysis type"
      >
        {SEGMENTS.map((s) => (
          <ToggleGroupItem key={s.category} value={s.category}>
            {s.label}
          </ToggleGroupItem>
        ))}
      </ToggleGroup>
      {/* Keyed by segment: switching remounts the checklist, which resets its checkbox choices. */}
      <ProcessChecklist
        key={category}
        filter={(p) => p.category === category && !p.requires_target}
        runLabel="Run selected"
      />
    </div>
  )
}
