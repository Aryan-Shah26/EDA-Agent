import { useState } from "react"
import { FileUpIcon } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Skeleton } from "@/components/ui/skeleton"
import { cn } from "@/lib/utils"
import { useSession } from "@/stores/session"

export const ACCEPT = ".csv,.tsv,.parquet,.json"

/** Full-screen drop zone shown until a dataset is loaded; skeletons while one loads. */
export function EmptyState() {
  const loading = useSession((s) => s.loading)
  const sid = useSession((s) => s.sid)
  const loadDataset = useSession((s) => s.loadDataset)
  const [dragging, setDragging] = useState(false)

  if (loading) return <LoadingSkeleton />

  const pick = (file: File | undefined) => {
    if (file) void loadDataset(file)
  }

  return (
    <main className="flex flex-1 flex-col items-center justify-center gap-6 p-6">
      <label
        onDragOver={(e) => {
          e.preventDefault()
          setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault()
          setDragging(false)
          pick(e.dataTransfer.files[0])
        }}
        className={cn(
          "flex w-full max-w-xl cursor-pointer flex-col items-center gap-3 rounded-xl border-2 border-dashed px-8 py-16 text-center transition-colors focus-within:border-primary hover:border-primary/60",
          dragging && "border-primary bg-primary/5",
        )}
      >
        <FileUpIcon className="size-8 text-muted-foreground" />
        <span className="text-lg font-medium">Drop a dataset here, or click to browse</span>
        <span className="text-sm text-muted-foreground">CSV, TSV, Parquet or JSON</span>
        <input
          type="file"
          accept={ACCEPT}
          className="sr-only"
          onChange={(e) => {
            const file = e.target.files?.[0]
            e.target.value = ""
            pick(file)
          }}
        />
      </label>
      <Button variant="outline" disabled={!sid} onClick={() => void loadDataset("sample")}>
        Try a sample dataset
      </Button>
    </main>
  )
}

function LoadingSkeleton() {
  return (
    <main className="mx-auto flex w-full max-w-3xl flex-1 flex-col justify-center gap-4 p-6" aria-busy="true">
      <Skeleton className="h-8 w-1/3" />
      <div className="grid grid-cols-4 gap-3">
        {Array.from({ length: 4 }, (_, i) => (
          <Skeleton key={i} className="h-20" />
        ))}
      </div>
      <Skeleton className="h-48" />
    </main>
  )
}
