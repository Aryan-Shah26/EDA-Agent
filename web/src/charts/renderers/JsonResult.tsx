/**
 * Fallback for result types without a dedicated renderer (including
 * `sandbox_result`): a collapsible JSON tree. The first level starts open, deeper
 * containers start closed.
 */
import { useState } from "react"
import { ChevronRightIcon } from "lucide-react"
import type { ProcessResult } from "@/api/types"

function Primitive({ value }: { value: unknown }) {
  if (value === null) return <span className="text-muted-foreground">null</span>
  if (typeof value === "string") return <span className="text-primary break-words">&quot;{value}&quot;</span>
  if (typeof value === "number") return <span className="text-series-2">{value}</span>
  return <span className="text-warning">{String(value)}</span>
}

function Node({ name, value, depth }: { name?: string; value: unknown; depth: number }) {
  const [open, setOpen] = useState(depth < 1)
  const label = name !== undefined && <span className="text-muted-foreground">{name}: </span>

  if (value === null || typeof value !== "object") {
    return (
      <div className="pl-4">
        {label}
        <Primitive value={value} />
      </div>
    )
  }

  const isArray = Array.isArray(value)
  const entries = Object.entries(value)
  const [openBrace, closeBrace] = isArray ? ["[", "]"] : ["{", "}"]
  return (
    <div className="pl-4">
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
        className="-ml-4 inline-flex items-center hover:text-foreground"
      >
        <ChevronRightIcon className={`size-3.5 transition-transform ${open ? "rotate-90" : ""}`} />
        {label}
        <span className="text-muted-foreground">
          {openBrace}
          {!open && ` ${entries.length} ${entries.length === 1 ? "item" : "items"} `}
          {!open && closeBrace}
        </span>
      </button>
      {open && (
        <>
          {entries.map(([key, child]) => (
            <Node key={key} name={isArray ? undefined : key} value={child} depth={depth + 1} />
          ))}
          <div className="text-muted-foreground">{closeBrace}</div>
        </>
      )}
    </div>
  )
}

export function JsonResult({ result }: { result: ProcessResult }) {
  return (
    <div className="num -ml-4 overflow-x-auto text-xs">
      <Node value={result} depth={0} />
    </div>
  )
}
