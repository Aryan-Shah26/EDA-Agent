/**
 * Per-card error boundary: a renderer that throws (bad payload shape, failed chart
 * embed) replaces only its own body with a message and a way to grab the raw JSON,
 * so one bad result never blanks the canvas.
 */
import { Component, type ReactNode } from "react"
import { CopyIcon } from "lucide-react"
import { toast } from "sonner"
import { Button } from "@/components/ui/button"

export async function copyJson(value: unknown): Promise<void> {
  try {
    await navigator.clipboard.writeText(JSON.stringify(value, null, 2))
    toast.success("Copied JSON")
  } catch {
    toast.error("Couldn't copy to the clipboard")
  }
}

interface Props {
  /** The raw result, offered through "Copy JSON" when rendering fails. */
  result: unknown
  children: ReactNode
}

export class CardErrorBoundary extends Component<Props, { failed: boolean }> {
  state = { failed: false }

  static getDerivedStateFromError() {
    return { failed: true }
  }

  componentDidCatch(error: Error) {
    console.error("Result card failed to render", error)
  }

  render() {
    if (!this.state.failed) return this.props.children
    return (
      <div className="flex items-center justify-between gap-3 rounded-md border border-destructive/40 bg-destructive/10 px-3 py-2 text-sm">
        <span>This result couldn&apos;t be displayed.</span>
        <Button variant="outline" size="sm" onClick={() => void copyJson(this.props.result)}>
          <CopyIcon /> Copy JSON
        </Button>
      </div>
    )
  }
}
