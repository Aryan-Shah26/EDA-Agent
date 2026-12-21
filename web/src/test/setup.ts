import "@testing-library/jest-dom/vitest"

// jsdom has no canvas: make the capability probe in `vega` (imported by chart tests)
// quietly report "unavailable" instead of logging "Not implemented" on every load.
HTMLCanvasElement.prototype.getContext = (() => null) as typeof HTMLCanvasElement.prototype.getContext

// jsdom has no ResizeObserver, which Radix primitives (checkbox, tooltip) construct on mount.
globalThis.ResizeObserver ??= class {
  observe() {}
  unobserve() {}
  disconnect() {}
}
