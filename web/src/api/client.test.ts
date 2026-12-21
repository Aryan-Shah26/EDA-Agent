import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, api } from "./client";

function mockFetch(status: number, body: unknown) {
  const fetchMock = vi.fn().mockImplementation(async () =>
    new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } }),
  );
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

afterEach(() => vi.unstubAllGlobals());

describe("api client", () => {
  it("rejects with an ApiError carrying the status and the server's error message", async () => {
    mockFetch(404, { error: "Session not found" });

    const err = await api.getDataset("x").catch((e: unknown) => e);

    expect(err).toBeInstanceOf(ApiError);
    expect((err as ApiError).status).toBe(404);
    expect((err as ApiError).message).toBe("Session not found");
  });

  it("falls back to a generic message when the error body is not JSON", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("<html>bad gateway</html>", { status: 502 })));

    const err = await api.listProcesses().catch((e: unknown) => e);

    expect(err).toBeInstanceOf(ApiError);
    expect((err as ApiError).status).toBe(502);
    expect((err as ApiError).message).toBeTruthy();
  });

  it("uploads datasets as multipart with the field name `file`", async () => {
    const fetchMock = mockFetch(200, { source_name: "a.csv" });
    const file = new File(["a,b\n1,2"], "a.csv", { type: "text/csv" });

    await api.uploadDataset("sid 1", file);

    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe("/api/sessions/sid%201/dataset");
    expect(init.method).toBe("POST");
    expect((init.body as FormData).get("file")).toBe(file);
    // The browser must set the multipart boundary itself.
    expect(new Headers(init.headers).has("Content-Type")).toBe(false);
  });

  it("reads settings with a plain GET", async () => {
    const fetchMock = mockFetch(200, { enable_sandbox: false, enable_hitl: true });

    await expect(api.getSettings("s")).resolves.toEqual({ enable_sandbox: false, enable_hitl: true });

    expect(fetchMock.mock.calls[0][0]).toBe("/api/sessions/s/settings");
  });

  it("sends JSON bodies for settings and target updates", async () => {
    const fetchMock = mockFetch(200, {});

    await api.updateSettings("s", { enable_hitl: true });
    await api.confirmTarget("s", "churned");

    const [settingsUrl, settingsInit] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(settingsUrl).toBe("/api/sessions/s/settings");
    expect(settingsInit.method).toBe("PATCH");
    expect(JSON.parse(settingsInit.body as string)).toEqual({ enable_hitl: true });
    const [targetUrl, targetInit] = fetchMock.mock.calls[1] as [string, RequestInit];
    expect(targetUrl).toBe("/api/sessions/s/target");
    expect(targetInit.method).toBe("PUT");
    expect(JSON.parse(targetInit.body as string)).toEqual({ column: "churned" });
  });
});
