/**
 * Overview tab (spec §5.2): what the dataset looks like at a glance.
 *
 * Top to bottom: stat tiles, data-quality flags (most severe first, coloured by
 * severity, prefixed with their column since messages don't always name it), the
 * 10-row preview (headers are the raw column names, in dataset order), the column dictionary (type, nulls, summary
 * statistics, optimization hint, description) and the domain-context section. A
 * dictionary upload changes column descriptions server-side, so the profile is
 * re-read afterwards and the dictionary table picks the new text up. Image upload
 * needs a vision model, so it is offered only when some LLM process is available
 * (i.e. an API key is set).
 */
import { useId, useRef, useState, type ReactNode } from "react"
import { AlertTriangleIcon, InfoIcon, OctagonAlertIcon, UploadIcon } from "lucide-react"
import { toast } from "sonner"
import { api } from "@/api/client"
import type { ColumnProfile, DatasetProfile, Flag, ProcessInfo, Severity } from "@/api/types"
import { DataTable, type DataTableColumn } from "@/components/DataTable"
import { ProcessChecklist } from "@/components/ProcessChecklist"
import { StatTile } from "@/components/StatTile"
import { Button } from "@/components/ui/button"
import { cn } from "@/lib/utils"
import { useSession } from "@/stores/session"

const SEVERITY_ORDER: Record<Severity, number> = { critical: 0, warning: 1, info: 2 }

const SEVERITY_STYLE: Record<Severity, { className: string; icon: typeof InfoIcon }> = {
  critical: { className: "text-destructive", icon: OctagonAlertIcon },
  warning: { className: "text-warning", icon: AlertTriangleIcon },
  info: { className: "text-muted-foreground", icon: InfoIcon },
}

const DICTIONARY_COLUMNS: DataTableColumn[] = [
  { key: "column" },
  { key: "type" },
  { key: "nulls", align: "right" },
  { key: "min", align: "right" },
  { key: "max", align: "right" },
  { key: "mean", align: "right" },
  { key: "std", align: "right" },
  { key: "distinct", align: "right" },
  { key: "optimization" },
  { key: "description" },
]

const isContext = (p: ProcessInfo) => p.category === "context"

/** Share of all cells that are null, as `5.77%`; `—` while the row count is unknown. */
function missingCells(profile: DatasetProfile): string {
  const cells = (profile.n_rows ?? 0) * profile.n_cols
  if (cells === 0) return "—"
  const nulls = profile.columns.reduce((sum, c) => sum + c.null_count, 0)
  return `${((nulls / cells) * 100).toLocaleString("en-US", { maximumFractionDigits: 2 })}%`
}

function dictionaryRow(c: ColumnProfile, hints: Record<string, string>) {
  const hint = hints[c.name]
  return {
    column: c.name,
    type: c.dtype,
    nulls: c.null_count,
    min: c.min_val,
    max: c.max_val,
    mean: c.mean,
    std: c.std,
    distinct: c.distinct_count,
    // "-" is the backend's "nothing to suggest"; show it as the table's empty dash.
    optimization: hint && hint !== "-" ? hint : null,
    description: c.description,
  }
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  const id = useId()
  return (
    <section aria-labelledby={id} className="flex flex-col gap-3">
      <h2 id={id} className="text-sm font-medium text-foreground">
        {title}
      </h2>
      {children}
    </section>
  )
}

function Flags({ flags }: { flags: Flag[] }) {
  if (flags.length === 0) return <p className="text-sm text-muted-foreground">No data-quality flags.</p>
  const sorted = [...flags].sort((a, b) => SEVERITY_ORDER[a.severity] - SEVERITY_ORDER[b.severity])
  return (
    <ul aria-label="Flags" className="flex flex-col gap-1.5">
      {sorted.map((f, i) => {
        const { className, icon: Icon } = SEVERITY_STYLE[f.severity]
        return (
          <li key={`${f.code}-${f.column ?? ""}-${i}`} className={cn("flex items-start gap-2 text-sm", className)}>
            <Icon className="mt-0.5 size-4 shrink-0" aria-hidden />
            <span>
              {f.column && <span className="num">{f.column} — </span>}
              {f.message}
            </span>
          </li>
        )
      })}
    </ul>
  )
}

interface UploadButtonProps {
  label: string
  accept: string
  busy: boolean
  onFile: (file: File) => void
}

/** A button that opens the file picker; the input is hidden but still labelled for assistive tech. */
function UploadButton({ label, accept, busy, onFile }: UploadButtonProps) {
  const input = useRef<HTMLInputElement>(null)
  return (
    <>
      <Button variant="outline" size="sm" disabled={busy} onClick={() => input.current?.click()}>
        <UploadIcon />
        {label}
      </Button>
      <input
        ref={input}
        type="file"
        accept={accept}
        aria-label={label}
        className="hidden"
        onChange={(e) => {
          const file = e.target.files?.[0]
          e.target.value = "" // lets the same file be picked again
          if (file) onFile(file)
        }}
      />
    </>
  )
}

function DomainContext() {
  const canDescribeImages = useSession((s) => s.processes.some((p) => p.cost === "llm" && p.available))
  const [busy, setBusy] = useState<"dictionary" | "image" | null>(null)

  /** Run one upload; results from a dataset that has since been replaced are dropped. */
  async function upload(kind: "dictionary" | "image", file: File) {
    const { sid, generation } = useSession.getState()
    if (!sid) return
    const stale = () => useSession.getState().generation !== generation
    setBusy(kind)
    try {
      if (kind === "dictionary") {
        const { mapped } = await api.uploadDictionary(sid, file)
        if (stale()) return
        const n = Object.keys(mapped).length
        toast.success(`Mapped context for ${n} ${n === 1 ? "column" : "columns"}`)
        await useSession.getState().refreshProfile()
      } else {
        const { label } = await api.uploadImage(sid, file)
        if (!stale()) toast.success(`Added image context: ${label}`)
      }
    } catch (e) {
      if (!stale()) toast.error(e instanceof Error ? e.message : "Upload failed")
    } finally {
      setBusy(null)
    }
  }

  return (
    <Section title="Domain context">
      <p className="text-sm text-muted-foreground">
        Add background the agent can use: a data dictionary describing your columns
        {canDescribeImages ? ", or a chart or diagram image" : ""}.
      </p>
      <div className="flex flex-wrap gap-2">
        <UploadButton
          label="Upload data dictionary"
          accept=".txt,.md"
          busy={busy !== null}
          onFile={(f) => void upload("dictionary", f)}
        />
        {canDescribeImages && (
          <UploadButton
            label="Upload image"
            accept=".png,.jpg,.jpeg"
            busy={busy !== null}
            onFile={(f) => void upload("image", f)}
          />
        )}
      </div>
      <ProcessChecklist filter={isContext} />
    </Section>
  )
}

export function OverviewTab() {
  const profile = useSession((s) => s.profile)
  if (!profile) return null

  const dictionary = profile.columns.map((c) => dictionaryRow(c, profile.optimization_hints))
  const previewColumns: DataTableColumn[] = profile.columns.map((c) => ({ key: c.name, header: c.name }))
  return (
    <div className="flex flex-col gap-8 text-foreground">
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <StatTile label="Rows" value={profile.n_rows == null ? "—" : profile.n_rows.toLocaleString("en-US")} />
        <StatTile label="Columns" value={profile.n_cols.toLocaleString("en-US")} />
        <StatTile label="Missing cells" value={missingCells(profile)} />
        <StatTile label="Flags" value={profile.flags.length.toLocaleString("en-US")} />
      </div>
      <Section title="Data-quality flags">
        <Flags flags={profile.flags} />
      </Section>
      <Section title="Preview">
        <DataTable rows={profile.preview} columns={previewColumns} />
      </Section>
      <Section title="Column dictionary">
        <DataTable rows={dictionary} columns={DICTIONARY_COLUMNS} className="max-h-[32rem]" />
      </Section>
      <DomainContext />
    </div>
  )
}
