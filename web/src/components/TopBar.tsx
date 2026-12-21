import { useRef } from "react"
import { PlusIcon, UploadIcon } from "lucide-react"
import { Button } from "@/components/ui/button"
import { ACCEPT } from "@/components/EmptyState"
import { SettingsPopover } from "@/components/SettingsPopover"
import type { DatasetProfile } from "@/api/types"
import { useSession } from "@/stores/session"

const plural = (n: number, word: string) => `${n.toLocaleString("en-US")} ${word}${n === 1 ? "" : "s"}`

/** `name · rows · cols · flags`, e.g. `churn.csv · 5,000 rows · 14 cols · 3 flags`. */
function DatasetChip({ profile }: { profile: DatasetProfile }) {
  const rows = profile.n_rows == null ? "rows unknown" : plural(profile.n_rows, "row")
  const flags = profile.flags.length === 0 ? "no flags" : plural(profile.flags.length, "flag")
  return (
    <span className="num truncate rounded-md border bg-card px-2.5 py-1 text-xs text-muted-foreground">
      <span className="text-foreground">{profile.source_name}</span>
      {` · ${rows} · ${plural(profile.n_cols, "col")} · ${flags}`}
    </span>
  )
}

export function TopBar({ profile }: { profile: DatasetProfile }) {
  const loadDataset = useSession((s) => s.loadDataset)
  const newSession = useSession((s) => s.newSession)
  const loading = useSession((s) => s.loading)
  const input = useRef<HTMLInputElement>(null)

  return (
    <header className="flex h-12 shrink-0 items-center gap-3 border-b px-4">
      <span className="text-sm font-semibold">EDA Agent</span>
      <DatasetChip profile={profile} />
      <div className="ml-auto flex items-center gap-1">
        <input
          ref={input}
          type="file"
          accept={ACCEPT}
          className="hidden"
          onChange={(e) => {
            const file = e.target.files?.[0]
            e.target.value = ""
            if (file) void loadDataset(file)
          }}
        />
        <Button variant="ghost" size="sm" disabled={loading} onClick={() => input.current?.click()}>
          <UploadIcon /> Replace dataset
        </Button>
        <SettingsPopover />
        <Button variant="ghost" size="sm" onClick={() => void newSession()}>
          <PlusIcon /> New session
        </Button>
      </div>
    </header>
  )
}
