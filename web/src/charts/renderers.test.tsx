import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { View, parse } from "vega"
import { compile } from "vega-lite"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import type { ProcessResult } from "@/api/types"
import { vegaConfig } from "@/charts/theme"
import { buildHeatmapSpec } from "@/charts/renderers/Heatmap"
import { capColumns, humanize, safeField } from "@/charts/fields"
import { rendererFor } from "@/charts/registry"
import { buildNullMatrixSpec } from "@/charts/renderers/NullMatrix"
import { JsonResult } from "@/charts/renderers/JsonResult"
import { TextResult } from "@/charts/renderers/TextResult"
import { ResultCard } from "@/components/ResultCard"
import { DataTable } from "@/components/DataTable"
import { downloadKind, toCsv } from "@/lib/download"

// jsdom has no canvas, so `vega-embed` is replaced by a stub that records every spec it is given.
const embed = vi.hoisted(() => vi.fn())
vi.mock("vega-embed", () => ({ default: embed }))

const FALLBACK = "This result couldn't be displayed."

type Spec = {
  data: { values: Record<string, unknown>[] }
  transform?: { fold?: string[] }[]
  encoding?: Record<string, { type?: string; field?: string }>
  layer?: unknown[]
}
const specs = () => embed.mock.calls.map((call) => call[1] as Spec)

const fixtures = import.meta.glob<ProcessResult>("../test/fixtures/*.json", { eager: true, import: "default" })
const fixtureEntries = Object.entries(fixtures).map(
  ([path, result]) => [path.split("/").pop()!.replace(".json", ""), result] as const,
)

const flush = () => act(async () => void (await new Promise((r) => setTimeout(r, 0))))

beforeEach(() => {
  embed.mockReset()
  embed.mockImplementation(async () => ({
    view: { resize: () => ({ runAsync: async () => {} }), container: () => null },
    finalize: vi.fn(),
  }))
})
afterEach(cleanup)

describe("fields", () => {
  it("escapes the characters Vega-Lite treats as nested access", () => {
    expect(safeField("price.usd")).toBe("price\\.usd")
    expect(safeField("Survived [y/n]")).toBe("Survived \\[y/n\\]")
    expect(safeField("a\\b")).toBe("a\\\\b")
    expect(safeField('a"b')).toBe('a\\"b')
    expect(safeField("it's")).toBe("it\\'s")
    expect(safeField("plain")).toBe("plain")
    expect(safeField("has space")).toBe("has space")
  })

  it("humanizes snake_case names, keeping existing capitals", () => {
    expect(humanize("null_pct")).toBe("Null pct")
    expect(humanize("support_tickets")).toBe("Support tickets")
    expect(humanize("Statistical Reason")).toBe("Statistical Reason")
    expect(humanize("Model")).toBe("Model")
    expect(humanize("MAE")).toBe("MAE")
    expect(humanize("F1-Score")).toBe("F1-Score")
  })

  it("caps and reports the original count", () => {
    expect(capColumns([1, 2, 3, 4], 2)).toEqual({ shown: [1, 2], total: 4 })
  })
})

describe("registry", () => {
  it("falls back to the JSON viewer for unknown and inherited type names", () => {
    expect(rendererFor("sandbox_result")).toBe(JsonResult)
    expect(rendererFor("constructor")).toBe(JsonResult)
  })
})

describe("ResultCard with real backend payloads", () => {
  it("has a fixture for every FREE process", () => {
    expect(fixtureEntries.length).toBeGreaterThanOrEqual(11)
  })

  it.each(fixtureEntries)("renders %s without the error fallback", async (name, result) => {
    render(<ResultCard title={name} result={result} cost="free" durationMs={42} />)
    await flush()
    expect(screen.queryByText(FALLBACK)).toBeNull()
    expect(screen.getByRole("heading", { name })).toBeInTheDocument()
    if (/heatmap|multi_chart|multi_chart_grouped|altair_boxplots|null_matrix/.test(result.type)) {
      expect(embed).toHaveBeenCalled()
    }
  })

  it("shows cost, duration and note", () => {
    render(<ResultCard title="T" result={{ type: "text", data: "hi", note: "Sampled" }} cost="llm" durationMs={1500} />)
    expect(screen.getByText("LLM")).toBeInTheDocument()
    expect(screen.getByText("1.5 s")).toBeInTheDocument()
    expect(screen.getByText("Sampled")).toBeInTheDocument()
  })

  it("renders an { error } result as a message", () => {
    render(<ResultCard title="T" result={{ error: "boom" }} />)
    expect(screen.getByText("boom")).toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Copy JSON" })).toBeNull()
  })

  it("opens the expanded view", () => {
    render(<ResultCard title="Missingness" result={{ type: "text", data: "hello" }} />)
    fireEvent.click(screen.getByRole("button", { name: "Expand" }))
    expect(within(screen.getByRole("dialog")).getByText("hello")).toBeInTheDocument()
  })
})

describe("chart specs are valid Vega-Lite", () => {
  const chartFixtures = fixtureEntries.filter(([, r]) =>
    ["heatmap", "multi_chart", "multi_chart_grouped", "altair_boxplots", "null_matrix", "automl_results"].includes(r.type),
  )

  // The embed mock cannot catch a malformed spec, so compile and run each real one headlessly.
  it.each(chartFixtures)("%s compiles and evaluates", async (name, result) => {
    render(<ResultCard title={name} result={result} />)
    await flush()
    expect(embed).toHaveBeenCalled()
    for (const spec of specs()) {
      const compiled = compile(spec as never, { config: vegaConfig }).spec
      const view = new View(parse(compiled), { renderer: "none" })
      await view.runAsync()
      expect(await view.toSVG()).toContain("<svg")
      view.finalize()
    }
  })

  // Real (non-mocked) Vega: names with `.`, `[]`, a space, both quote kinds and a backslash must
  // survive the fold, otherwise the whole card falls back to the error state.
  const NASTY = ["price.usd", "Survived [y/n]", "has space", 'a"b', '"quoted', "'x", "it's", "c\\d"]

  async function run(spec: unknown) {
    const view = new View(parse(compile(spec as never, { config: vegaConfig }).spec), { renderer: "none" })
    await view.runAsync()
    return view
  }

  it("keeps escaped column names addressable end to end in a heatmap", async () => {
    const matrix = NASTY.map((_, i) => NASTY.map((_, j) => (i === j ? 1 : (i + j) / 20)))
    const view = await run(buildHeatmapSpec(NASTY, matrix))
    const cells = view.data("data_0") as { __col: string; __row: string; __value: number }[]
    expect(cells).toHaveLength(NASTY.length ** 2)
    NASTY.forEach((row, i) =>
      NASTY.forEach((col, j) => {
        const cell = cells.find((c) => c.__row === row && c.__col === col)
        expect(cell?.__value, `${row} x ${col}`).toBe(matrix[i][j])
      }),
    )
    await view.toSVG()
    view.finalize()
  })

  it("keeps escaped column names addressable end to end in a null matrix", async () => {
    const data = Object.fromEntries(NASTY.map((name, i) => [name, [0, i % 2]]))
    const view = await run(buildNullMatrixSpec(data))
    const cells = view.data("data_0") as { __col: string; __row: number; __state: string }[]
    expect(cells).toHaveLength(NASTY.length * 2)
    NASTY.forEach((name, i) => {
      expect(cells.find((c) => c.__col === name && c.__row === 0)?.__state, name).toBe("present")
      expect(cells.find((c) => c.__col === name && c.__row === 1)?.__state, name).toBe(i % 2 ? "missing" : "present")
    })
    await view.toSVG()
    view.finalize()
  })

  it("emits literal escaped fold fields", () => {
    const fold = (buildHeatmapSpec(NASTY, []) as unknown as Spec).transform?.[0].fold
    expect(fold).toEqual([
      "price\\.usd",
      "Survived \\[y/n\\]",
      "has space",
      'a\\"b',
      '\\"quoted',
      "\\'x",
      "it\\'s",
      "c\\\\d",
    ])
  })
})

describe("heatmap", () => {
  it("references every column through safeField (Review Focus #1)", async () => {
    const columns = ["price.usd", "Survived [y/n]"]
    const result = {
      type: "heatmap",
      columns,
      matrix: [
        [1, -0.4],
        [-0.4, 1],
      ],
    }
    render(<ResultCard title="Corr" result={result} />)
    await waitFor(() => expect(embed).toHaveBeenCalledTimes(1))

    const spec = specs()[0]
    expect(spec.transform?.[0].fold).toEqual(["price\\.usd", "Survived \\[y/n\\]"])
    // The rows carry the raw names as flat keys, which is what the escaped fold addresses.
    expect(Object.keys(spec.data.values[0])).toEqual(expect.arrayContaining(columns))
  })

  it("caps wide matrices at 40 columns (Review Focus #2)", async () => {
    const columns = Array.from({ length: 200 }, (_, i) => `c${i}`)
    const matrix = columns.map(() => columns.map(() => 0.1))
    render(<ResultCard title="Corr" result={{ type: "heatmap", columns, matrix }} />)
    expect(screen.getByText("Showing 40 of 200 columns")).toBeInTheDocument()
    await waitFor(() => expect(embed).toHaveBeenCalledTimes(1))
    expect(specs()[0].transform?.[0].fold).toHaveLength(40)
    expect(specs()[0].data.values).toHaveLength(40)
  })

  it("leaves undefined (null) cells out and labels only small matrices", () => {
    const small = buildHeatmapSpec(["a", "b"], [[1, null], [null, 1]]) as unknown as Spec
    expect(small.layer).toHaveLength(2)
    const wide = Array.from({ length: 13 }, (_, i) => `c${i}`)
    const big = buildHeatmapSpec(wide, wide.map(() => wide.map(() => 0))) as unknown as Spec
    expect(big.layer).toHaveLength(1)
  })
})

describe("multi_chart", () => {
  it("draws histograms on a quantitative x-axis built from the bin edges", async () => {
    const result = { type: "multi_chart", data: { age: { kind: "histogram", counts: [3, 5], bin_edges: [0, 10, 40] } } }
    render(<ResultCard title="Dist" result={result} />)
    await waitFor(() => expect(embed).toHaveBeenCalledTimes(1))

    const spec = specs()[0]
    expect(spec.encoding?.x.type).toBe("quantitative")
    expect(spec.encoding?.x2.field).toBe("x2")
    expect(spec.data.values).toEqual([
      { x: 0, x2: 10, count: 3 },
      { x: 10, x2: 40, count: 5 },
    ])
  })

  it("renders categorical counts as bars in the sent order", async () => {
    const result = { type: "multi_chart", data: { plan: { kind: "bar", labels: ["free", "pro"], values: [9, 4] } } }
    render(<ResultCard title="Dist" result={result} />)
    await waitFor(() => expect(embed).toHaveBeenCalledTimes(1))
    expect(specs()[0].data.values).toEqual([
      { label: "free", count: 9 },
      { label: "pro", count: 4 },
    ])
  })

  it("renders at most 24 charts and says so", async () => {
    const data = Object.fromEntries(
      Array.from({ length: 30 }, (_, i) => [`col${i}`, { kind: "histogram", counts: [1], bin_edges: [0, 1] }]),
    )
    render(<ResultCard title="Dist" result={{ type: "multi_chart", data }} />)
    expect(screen.getByText("Showing 24 of 30 columns")).toBeInTheDocument()
    await waitFor(() => expect(embed).toHaveBeenCalledTimes(24))
  })
})

describe("table", () => {
  it("formats numeric pct/ratio/percent columns as percentages", () => {
    const result = { type: "table", data: [{ column: "a", null_pct: 0.6914, null_count: 3457, mix_ratio: null }] }
    render(<ResultCard title="Missing" result={result} />)
    expect(screen.getByText("69.14%")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Null pct" })).toBeInTheDocument()
    expect(screen.getByText("3,457")).toBeInTheDocument()
  })

  it("renders nested objects as compact JSON instead of throwing", () => {
    render(<ResultCard title="Models" result={{ type: "table", data: [{ model: "X", space: { C: { low: 1 } } }] }} />)
    expect(screen.getByText('{"C":{"low":1}}')).toBeInTheDocument()
  })
})

describe("text", () => {
  it("drops images and opens links in a new tab without opener access", () => {
    const { container } = render(
      <TextResult result={{ type: "text", data: "See ![x](https://evil.example/pixel.png) and [docs](https://example.com)." }} />,
    )

    expect(container.querySelector("img")).toBeNull()
    const link = screen.getByRole("link", { name: "docs" })
    expect(link).toHaveAttribute("href", "https://example.com")
    expect(link).toHaveAttribute("target", "_blank")
    expect(link).toHaveAttribute("rel", "noopener noreferrer")
  })
})

describe("DataTable sorting", () => {
  const column = (n: number) => screen.getAllByRole("row").slice(1).map((r) => within(r).getAllByRole("cell")[n].textContent)

  it("sorts ascending, then descending, with missing values always last", () => {
    render(
      <DataTable
        rows={[
          { name: "b", n: 2 },
          { name: "c", n: null },
          { name: "a", n: 10 },
        ]}
      />,
    )
    expect(column(0)).toEqual(["b", "c", "a"])
    fireEvent.click(screen.getByRole("button", { name: "N" }))
    expect(column(1)).toEqual(["2", "10", "—"])
    fireEvent.click(screen.getByRole("button", { name: "N" }))
    expect(column(1)).toEqual(["10", "2", "—"])
  })
})

describe("a renderer that throws", () => {
  it("shows the fallback with a Copy JSON action when the payload has the wrong shape", () => {
    const spy = vi.spyOn(console, "error").mockImplementation(() => {})
    render(<ResultCard title="Bad" result={{ type: "heatmap", columns: 5, matrix: [] }} />)
    expect(screen.getByText(FALLBACK)).toBeInTheDocument()
    expect(screen.getAllByRole("button", { name: /Copy JSON/ }).length).toBeGreaterThan(0)
    spy.mockRestore()
  })

  it("shows the fallback when the chart fails to embed", async () => {
    const spy = vi.spyOn(console, "error").mockImplementation(() => {})
    embed.mockRejectedValue(new Error("bad spec"))
    render(<ResultCard title="Dist" result={{ type: "multi_chart", data: { a: { kind: "bar", labels: ["x"], values: [1] } } }} />)
    expect(await screen.findByText(FALLBACK)).toBeInTheDocument()
    spy.mockRestore()
  })
})

describe("downloads", () => {
  it("picks PNG for charts, CSV for tables and nothing for text", () => {
    expect(downloadKind({ type: "heatmap" })).toBe("png")
    expect(downloadKind({ type: "table", data: [{ a: 1 }] })).toBe("csv")
    expect(downloadKind({ type: "automl_results", leaderboard: [{ Model: "x" }] })).toBe("csv")
    expect(downloadKind({ type: "text", data: "hi" })).toBeNull()
  })

  it("quotes CSV fields and serialises nested values", () => {
    expect(toCsv([{ a: 'x,"y"', b: { k: 1 }, c: null }])).toBe('a,b,c\n"x,""y""","{""k"":1}",')
  })
})
