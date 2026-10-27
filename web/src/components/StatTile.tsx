import { cn } from "@/lib/utils"

export interface StatTileProps {
  label: string
  value: string
  className?: string
}

/** One headline number (spec §5.2): small muted label above a large tabular-mono value. */
export function StatTile({ label, value, className }: StatTileProps) {
  return (
    <div role="group" aria-label={label} className={cn("rounded-xl border bg-card px-4 py-3", className)}>
      <div className="text-xs text-muted-foreground">{label}</div>
      <div className="num mt-1 text-2xl font-medium text-foreground">{value}</div>
    </div>
  )
}
