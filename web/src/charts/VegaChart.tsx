/**
 * Mounts one Vega-Lite spec with `vega-embed` and keeps it fitted to its container.
 *
 * `vega-embed` is imported lazily so the (large) Vega bundle stays out of the
 * initial load. Embed failures are re-thrown during render so the surrounding
 * card's error boundary shows its fallback instead of an empty box. The live view
 * is registered with the nearest `ChartViewsContext` so `ResultCard` can export
 * PNGs. Callers must pass a referentially stable `spec` (memoise it): a new
 * object re-embeds the chart.
 */
import { createContext, useContext, useEffect, useId, useRef, useState } from "react"
import type { View } from "vega"
import type { VisualizationSpec } from "vega-embed"
import { vegaConfig } from "@/charts/theme"

export type Spec = Record<string, unknown>

type Embed = (typeof import("vega-embed"))["default"]
let embedModule: Promise<Embed> | undefined

/** One shared lazy import (concurrent charts reuse it); a failed load is retried next time. */
function loadEmbed(): Promise<Embed> {
  embedModule ??= import("vega-embed").then(
    (m) => m.default,
    (e: unknown) => {
      embedModule = undefined
      throw e
    },
  )
  return embedModule
}

/** Lets a card collect the views of every chart rendered inside it. */
export interface ChartViews {
  register: (id: string, view: View) => () => void
}
export const ChartViewsContext = createContext<ChartViews | null>(null)

export function VegaChart({ spec, className }: { spec: Spec; className?: string }) {
  const host = useRef<HTMLDivElement>(null)
  const views = useContext(ChartViewsContext)
  const id = useId()
  const [error, setError] = useState<Error | null>(null)
  if (error) throw error

  useEffect(() => {
    let cancelled = false
    let finalize: (() => void) | undefined
    let unregister: (() => void) | undefined
    let observer: ResizeObserver | undefined

    void (async () => {
      try {
        const embed = await loadEmbed()
        if (cancelled || !host.current) return
        const result = await embed(host.current, spec as VisualizationSpec, {
          actions: false,
          mode: "vega-lite",
          renderer: "canvas",
          config: vegaConfig,
        })
        finalize = result.finalize
        if (cancelled) return finalize()
        unregister = views?.register(id, result.view)
        // The resizable split changes container width without a window resize event.
        if (typeof ResizeObserver !== "undefined") {
          observer = new ResizeObserver(() => void result.view.resize().runAsync())
          observer.observe(host.current)
        }
      } catch (e) {
        if (!cancelled) setError(e instanceof Error ? e : new Error(String(e)))
      }
    })()

    return () => {
      cancelled = true
      observer?.disconnect()
      unregister?.()
      finalize?.()
    }
  }, [spec, views, id])

  return <div ref={host} className={className} />
}
