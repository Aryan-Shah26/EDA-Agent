/**
 * Playwright config for the single end-to-end smoke test (spec §7).
 *
 * Two web servers: the FastAPI app (factory mode, scripted fake LLM so no API key is
 * needed) and the Vite dev server, which proxies `/api` to it. The API server uses the
 * repo venv's Python when one exists so the run works without an activated venv, and
 * falls back to `python` on PATH (CI). `reuseExistingServer` lets a dev server that is
 * already running be reused locally; CI always starts fresh ones.
 */
import { existsSync } from "node:fs"
import path from "node:path"
import { defineConfig, devices } from "@playwright/test"

const repoRoot = path.resolve(import.meta.dirname, "..")
const venvPython = path.join(repoRoot, "venv", process.platform === "win32" ? "Scripts" : "bin", "python")
const python = existsSync(venvPython) || existsSync(`${venvPython}.exe`) ? JSON.stringify(venvPython) : "python"

export default defineConfig({
  testDir: "./e2e",
  timeout: 60_000,
  expect: { timeout: 15_000 },
  reporter: "list",
  use: { baseURL: "http://localhost:5173", trace: "retain-on-failure" },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
  webServer: [
    {
      command: `${python} -m uvicorn --factory api.main:create_app --port 8000`,
      cwd: "..",
      url: "http://localhost:8000/api/processes",
      env: { ...(process.env as Record<string, string>), EDA_FAKE_LLM: "1" },
      reuseExistingServer: !process.env.CI,
      timeout: 120_000,
    },
    {
      command: "npm run dev:web",
      url: "http://localhost:5173",
      reuseExistingServer: !process.env.CI,
      timeout: 120_000,
    },
  ],
})
