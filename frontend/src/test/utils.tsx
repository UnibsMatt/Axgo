import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render } from "@testing-library/react";
import type { ReactElement } from "react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { vi } from "vitest";
import { Toaster } from "@/components/Toaster";

export interface RecordedCall {
  method: string;
  path: string;
  url: string;
  body: unknown;
}

type JsonLike = string | number | boolean | null | unknown[] | { [key: string]: unknown };
type Handler = ((call: RecordedCall) => unknown) | JsonLike;

/**
 * Install a fetch mock routing "METHOD /path" (path relative to /api/v1, no query string) to a JSON value
 * or a function returning one. Unmatched requests return 404 with the contract error body.
 */
export function mockApi(handlers: Record<string, Handler>) {
  const calls: RecordedCall[] = [];
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
    const method = (init?.method ?? "GET").toUpperCase();
    const u = new URL(url, "http://localhost");
    const path = u.pathname.replace(/^\/api\/v1/, "");
    let body: unknown = init?.body;
    if (typeof body === "string") {
      try {
        body = JSON.parse(body);
      } catch {
        /* keep string */
      }
    }
    const call: RecordedCall = { method, path, url: u.pathname + u.search, body };
    calls.push(call);
    const key = `${method} ${path}`;
    if (!(key in handlers)) {
      return new Response(JSON.stringify({ error: { code: "not_found", message: `No mock for ${key}` } }), { status: 404, headers: { "Content-Type": "application/json" } });
    }
    const h = handlers[key];
    const value = typeof h === "function" ? (h as (c: RecordedCall) => unknown)(call) : h;
    if (value === undefined) return new Response(null, { status: 204 });
    return new Response(JSON.stringify(value), { status: 200, headers: { "Content-Type": "application/json" } });
  });
  vi.stubGlobal("fetch", fetchMock);
  return {
    calls,
    find: (method: string, path: string) => calls.filter((c) => c.method === method && c.path === path),
  };
}

export function renderWithProviders(ui: ReactElement, { route = "/", path = "*" }: { route?: string; path?: string } = {}) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false, staleTime: Infinity }, mutations: { retry: false } } });
  const result = render(
    <QueryClientProvider client={qc}>
      <MemoryRouter initialEntries={[route]}>
        <Routes>
          <Route path={path} element={ui} />
          <Route path="*" element={<div data-testid="navigated" />} />
        </Routes>
      </MemoryRouter>
      <Toaster />
    </QueryClientProvider>,
  );
  return { ...result, qc };
}

/** Minimal EventSource fake capturing instances so tests can emit server events. */
export class FakeEventSource {
  static instances: FakeEventSource[] = [];
  url: string;
  onopen: (() => void) | null = null;
  onerror: (() => void) | null = null;
  listeners = new Map<string, ((e: MessageEvent) => void)[]>();
  closed = false;
  constructor(url: string) {
    this.url = url;
    FakeEventSource.instances.push(this);
  }
  addEventListener(type: string, cb: (e: MessageEvent) => void) {
    this.listeners.set(type, [...(this.listeners.get(type) ?? []), cb]);
  }
  close() {
    this.closed = true;
  }
  emit(type: string, data: unknown) {
    for (const cb of this.listeners.get(type) ?? []) cb(new MessageEvent(type, { data: JSON.stringify(data) }));
  }
}

// ------------------------------------------------------------------ fixtures
export const project = (overrides: Record<string, unknown> = {}) => ({
  id: "p1",
  name: "Parts",
  description: "",
  task_type: "classification",
  multi_label: false,
  metadata: {},
  created_at: "2026-01-01T00:00:00Z",
  updated_at: "2026-01-01T00:00:00Z",
  stats: { datasets: 1, images: 2, annotated: 0, classes: 2, jobs: 0, models: 0 },
  ...overrides,
});

export const stats = (overrides: Record<string, unknown> = {}) => ({
  total: 2,
  annotated: 0,
  unannotated: 2,
  per_split: { train: 0, val: 0, test: 0, unassigned: 2 },
  per_class: {},
  per_anomaly_label: {},
  per_defect_category: {},
  with_masks: 0,
  image_size: { min_width: 64, max_width: 64, min_height: 64, max_height: 64 },
  ...overrides,
});

export const dataset = (overrides: Record<string, unknown> = {}) => ({
  id: "d1",
  project_id: "p1",
  name: "Main",
  description: "",
  created_at: "2026-01-01T00:00:00Z",
  item_count: 2,
  stats: stats(),
  latest_version: null,
  ...overrides,
});

export const item = (id: string, overrides: Record<string, unknown> = {}) => ({
  id,
  dataset_id: "d1",
  original_name: `${id}.png`,
  width: 64,
  height: 48,
  size_bytes: 1000,
  split: "unassigned",
  created_at: "2026-01-01T00:00:00Z",
  image_url: `/api/v1/datasets/d1/images/${id}/file`,
  thumbnail_url: `/api/v1/datasets/d1/images/${id}/thumbnail`,
  annotation: null,
  ...overrides,
});

export const annotation = (itemId: string, overrides: Record<string, unknown> = {}) => ({
  id: `a-${itemId}`,
  item_id: itemId,
  dataset_id: "d1",
  status: "annotated",
  labels: [],
  anomaly_label: null,
  defect_category: null,
  has_mask: false,
  mask_url: null,
  mask_revision: 0,
  updated_at: "2026-01-01T00:00:00Z",
  ...overrides,
});
