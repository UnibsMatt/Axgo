# Vision Platform — Dashboard

React + Vite + TypeScript + Tailwind dashboard for the Vision Platform. It talks only to the REST/SSE API
described in [`../docs/api.md`](../docs/api.md) (base `/api/v1`).

## Development

```bash
npm install
npm run dev          # http://localhost:5173, proxies /api -> http://localhost:8000 (override with VITE_BACKEND_URL)
npm test             # Vitest + Testing Library (fetch/EventSource/XHR mocked)
npm run build        # type-check (tsc -b) + production bundle in dist/
```

## Structure

```
src/
  app/            router, layout, query client
  components/     UI primitives, toasts, schema-form (JSON-Schema → form renderer)
  features/       dashboard, projects, datasets, annotations/{classification,anomaly}, training,
                  monitoring (jobs), models (registry/compare), exports, hardware
  hooks/          useEventStream (SSE → TanStack Query cache), useHotkeys, useSelection
  services/       typed API client, query keys, formatting
  stores/         Zustand stores (toasts, UI prefs)
  types/          API types mirroring docs/api.md
```

## Routes

| Route | Module |
|---|---|
| `/` | Overview (counts, CPU/RAM/disk/GPU charts) |
| `/projects`, `/projects/:id` | Projects, classes, datasets, training history, models |
| `/datasets/:id` | Gallery, upload (images / folder / ZIP), stats, splits, versions, export |
| `/datasets/:id/annotate` | Classification or anomaly annotation (segmentation: planned) |
| `/training/new` | Training wizard (forms generated from each model's `config_schema`) |
| `/jobs`, `/jobs/:id` | Job list, live monitoring (SSE), logs, checkpoints, cancel/retry |
| `/models`, `/models/:id`, `/models/compare?ids=` | Model registry, evaluation report, compare |
| `/exports` | Export center |
| `/hardware`, `/settings` | Hardware/workers, API key |

Model-specific UI is never hard-coded: architectures, their parameters, capabilities and export formats all
come from `GET /api/v1/models/registry`.

## Docker

`Dockerfile` builds the bundle and serves it with nginx; `nginx.conf` proxies `/api/` to `backend:8000`
(SSE unbuffered) and falls back to `index.html` for client-side routes. Build context: `./frontend`.
