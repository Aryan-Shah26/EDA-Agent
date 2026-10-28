/**
 * Error boundary around each workspace panel (every tab page and the chat pane): a
 * page that throws while rendering shows a message and a reload button in its own
 * panel instead of unmounting the whole app. Reloading is safe because the server
 * holds the session, so the page rehydrates from it.
 */
import { Component, type ReactNode } from "react"
import { RotateCwIcon } from "lucide-react"
import { Button } from "@/components/ui/button"

interface Props {
  children: ReactNode
  /** Injected in tests; defaults to a full page reload. */
  onReload?: () => void
}

export class PanelErrorBoundary extends Component<Props, { failed: boolean }> {
  state = { failed: false }

  static getDerivedStateFromError() {
    return { failed: true }
  }

  componentDidCatch(error: Error) {
    console.error("Panel failed to render", error)
  }

  render() {
    if (!this.state.failed) return this.props.children
    const reload = this.props.onReload ?? (() => window.location.reload())
    return (
      <div
        role="alert"
        className="m-4 flex items-center justify-between gap-3 rounded-md border border-destructive/40 bg-destructive/10 px-3 py-2 text-sm text-foreground"
      >
        <span>This panel couldn&apos;t be displayed.</span>
        <Button variant="outline" size="sm" onClick={reload}>
          <RotateCwIcon /> Reload
        </Button>
      </div>
    )
  }
}
