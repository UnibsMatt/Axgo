// Typed REST client for /api/v1 (see docs/api.md).
import type {
  Annotation,
  AnnotationUpsert,
  Artifact,
  BulkAnnotation,
  Checkpoint,
  CompareResponse,
  Dataset,
  DatasetItem,
  DatasetStats,
  DatasetVersion,
  ExportDatasetFormat,
  GpuStats,
  HardwareResponse,
  Health,
  ImageQuery,
  ImportFormat,
  Job,
  JobKind,
  JobStatus,
  LabelClass,
  LogsResponse,
  MetricPoint,
  ModelDescriptor,
  ModelExport,
  ModelStatus,
  ModelVersion,
  Overview,
  Page,
  Project,
  ProjectCreate,
  Split,
  SplitRequest,
  SystemStats,
  TaskType,
  TrainingRequest,
  UploadReport,
  ValidationResult,
} from "@/types/api";

export const API_BASE = "/api/v1";
const API_KEY_STORAGE = "vp.apiKey";

export function getApiKey(): string | null {
  try {
    return localStorage.getItem(API_KEY_STORAGE);
  } catch {
    return null;
  }
}

export function setApiKey(key: string | null): void {
  if (key) localStorage.setItem(API_KEY_STORAGE, key);
  else localStorage.removeItem(API_KEY_STORAGE);
}

export class ApiError extends Error {
  constructor(
    public status: number,
    public code: string,
    message: string,
    public details?: unknown,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

type Query = Record<string, string | number | boolean | null | undefined | string[]>;

function buildQuery(query?: Query): string {
  if (!query) return "";
  const params = new URLSearchParams();
  for (const [k, v] of Object.entries(query)) {
    if (v === undefined || v === null || v === "") continue;
    params.set(k, Array.isArray(v) ? v.join(",") : String(v));
  }
  const s = params.toString();
  return s ? `?${s}` : "";
}

/** Absolute (same-origin) URL for an API path or an already-prefixed URL; appends api_key for <img>/download links. */
export function apiUrl(pathOrUrl: string, query?: Query): string {
  const base = pathOrUrl.startsWith("/api/") ? pathOrUrl : `${API_BASE}${pathOrUrl}`;
  const key = getApiKey();
  const q = buildQuery({ ...(query ?? {}), ...(key ? { api_key: key } : {}) });
  if (!q) return base;
  return base.includes("?") ? `${base}&${q.slice(1)}` : `${base}${q}`;
}

function headers(extra?: Record<string, string>): Record<string, string> {
  const h: Record<string, string> = { Accept: "application/json", ...(extra ?? {}) };
  const key = getApiKey();
  if (key) h["X-API-Key"] = key;
  return h;
}

async function parseError(res: Response): Promise<ApiError> {
  let code = `http_${res.status}`;
  let message = res.statusText || `Request failed (${res.status})`;
  let details: unknown;
  try {
    const body = await res.json();
    if (body?.error) {
      code = body.error.code ?? code;
      message = body.error.message ?? message;
      details = body.error.details;
    } else if (body?.detail) {
      message = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
      details = body.detail;
    }
  } catch {
    /* non-JSON error */
  }
  return new ApiError(res.status, code, message, details);
}

export async function request<T>(
  method: string,
  path: string,
  opts: { query?: Query; body?: unknown; form?: FormData; signal?: AbortSignal } = {},
): Promise<T> {
  const init: RequestInit = { method, headers: headers(), signal: opts.signal };
  if (opts.form) {
    init.body = opts.form;
  } else if (opts.body !== undefined) {
    init.body = JSON.stringify(opts.body);
    init.headers = headers({ "Content-Type": "application/json" });
  }
  const res = await fetch(`${API_BASE}${path}${buildQuery(opts.query)}`, init);
  if (!res.ok) throw await parseError(res);
  if (res.status === 204) return undefined as T;
  const text = await res.text();
  return (text ? JSON.parse(text) : undefined) as T;
}

/** Multipart upload with progress reporting (XHR, since fetch has no upload progress). */
export function uploadForm<T>(path: string, form: FormData, onProgress?: (fraction: number) => void): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API_BASE}${path}`);
    const key = getApiKey();
    if (key) xhr.setRequestHeader("X-API-Key", key);
    xhr.setRequestHeader("Accept", "application/json");
    if (xhr.upload && onProgress) {
      xhr.upload.onprogress = (e) => {
        if (e.lengthComputable) onProgress(e.loaded / e.total);
      };
    }
    xhr.onload = () => {
      let body: unknown = undefined;
      try {
        body = xhr.responseText ? JSON.parse(xhr.responseText) : undefined;
      } catch {
        body = undefined;
      }
      if (xhr.status >= 200 && xhr.status < 300) {
        onProgress?.(1);
        resolve(body as T);
      } else {
        const err = (body as { error?: { code?: string; message?: string; details?: unknown } })?.error;
        reject(new ApiError(xhr.status, err?.code ?? `http_${xhr.status}`, err?.message ?? `Upload failed (${xhr.status})`, err?.details));
      }
    };
    xhr.onerror = () => reject(new ApiError(0, "network_error", "Network error during upload"));
    xhr.send(form);
  });
}

/** Relative path of a File (folder uploads) or its name. */
export function fileRelativePath(file: File): string {
  const rel = (file as File & { webkitRelativePath?: string }).webkitRelativePath;
  return rel && rel.length > 0 ? rel : file.name;
}

export function buildUploadForm(files: File[], importFormat: ImportFormat = "auto", split?: Split): FormData {
  const form = new FormData();
  for (const f of files) form.append("files", f, fileRelativePath(f));
  form.append("import_format", importFormat);
  if (split) form.append("split", split);
  return form;
}

// ------------------------------------------------------------------ endpoints
export const api = {
  health: () => request<Health>("GET", "/health"),
  hardware: () => request<HardwareResponse>("GET", "/hardware"),

  monitoring: {
    overview: () => request<Overview>("GET", "/monitoring/overview"),
    system: () => request<SystemStats>("GET", "/monitoring/system"),
    gpu: () => request<GpuStats>("GET", "/monitoring/gpu"),
  },

  projects: {
    list: () => request<Project[]>("GET", "/projects"),
    get: (id: string) => request<Project>("GET", `/projects/${id}`),
    create: (body: ProjectCreate) => request<Project>("POST", "/projects", { body }),
    update: (id: string, body: Partial<ProjectCreate>) => request<Project>("PATCH", `/projects/${id}`, { body }),
    remove: (id: string) => request<void>("DELETE", `/projects/${id}`),
    classes: (id: string) => request<LabelClass[]>("GET", `/projects/${id}/classes`),
    createClass: (id: string, body: { name: string; color?: string; description?: string }) =>
      request<LabelClass>("POST", `/projects/${id}/classes`, { body }),
  },

  classes: {
    update: (id: string, body: { name?: string; color?: string; description?: string }) =>
      request<LabelClass>("PATCH", `/classes/${id}`, { body }),
    remove: (id: string) => request<void>("DELETE", `/classes/${id}`),
  },

  datasets: {
    list: (projectId?: string) => request<Dataset[]>("GET", "/datasets", { query: { project_id: projectId } }),
    get: (id: string) => request<Dataset>("GET", `/datasets/${id}`),
    create: (body: { project_id: string; name: string; description?: string }) =>
      request<Dataset>("POST", "/datasets", { body }),
    update: (id: string, body: { name?: string; description?: string }) =>
      request<Dataset>("PATCH", `/datasets/${id}`, { body }),
    remove: (id: string) => request<void>("DELETE", `/datasets/${id}`),
    upload: (id: string, files: File[], importFormat: ImportFormat, split?: Split, onProgress?: (f: number) => void) =>
      uploadForm<UploadReport>(`/datasets/${id}/upload`, buildUploadForm(files, importFormat, split), onProgress),
    images: (id: string, q: ImageQuery = {}) =>
      request<Page<DatasetItem>>("GET", `/datasets/${id}/images`, { query: q as Query }),
    deleteImage: (id: string, itemId: string) => request<void>("DELETE", `/datasets/${id}/images/${itemId}`),
    deleteImages: (id: string, itemIds: string[]) =>
      request<{ deleted: number }>("POST", `/datasets/${id}/images/delete`, { body: { item_ids: itemIds } }),
    stats: (id: string) => request<DatasetStats>("GET", `/datasets/${id}/stats`),
    autoSplit: (id: string, body: SplitRequest) => request<DatasetStats>("POST", `/datasets/${id}/splits`, { body }),
    setSplit: (id: string, itemIds: string[], split: Split) =>
      request<{ updated: number }>("POST", `/datasets/${id}/items/split`, { body: { item_ids: itemIds, split } }),
    versions: (id: string) => request<DatasetVersion[]>("GET", `/datasets/${id}/versions`),
    createVersion: (id: string, note = "") => request<DatasetVersion>("POST", `/datasets/${id}/versions`, { body: { note } }),
    exportUrl: (id: string, format: ExportDatasetFormat, versionId?: string) =>
      apiUrl(`/datasets/${id}/export`, { format, version_id: versionId }),
  },

  annotations: {
    list: (datasetId: string, itemIds?: string[]) =>
      request<Annotation[]>("GET", "/annotations", { query: { dataset_id: datasetId, item_ids: itemIds } }),
    upsert: (body: AnnotationUpsert) => request<Annotation>("POST", "/annotations", { body }),
    bulk: (body: BulkAnnotation) => request<{ updated: number }>("POST", "/annotations/bulk", { body }),
    saveMask: (itemId: string, png: Blob) => {
      const form = new FormData();
      form.append("file", png, `${itemId}.png`);
      return request<Annotation>("PUT", `/annotations/${itemId}/mask`, { form });
    },
    maskUrl: (itemId: string, rev?: number) => apiUrl(`/annotations/${itemId}/mask`, { rev }),
    deleteMask: (itemId: string) => request<void>("DELETE", `/annotations/${itemId}/mask`),
    reset: (itemId: string) => request<void>("DELETE", `/annotations/${itemId}`),
  },

  registry: {
    list: (family?: TaskType) => request<ModelDescriptor[]>("GET", "/models/registry", { query: { family } }),
    get: (family: string, name: string) => request<ModelDescriptor>("GET", `/models/registry/${family}/${name}`),
  },

  training: {
    validate: (body: TrainingRequest) => request<ValidationResult>("POST", "/training/validate", { body }),
    create: (body: TrainingRequest) => request<Job>("POST", "/training/jobs", { body }),
    list: (q: { project_id?: string; status?: JobStatus | ""; kind?: JobKind | ""; limit?: number } = {}) =>
      request<Job[]>("GET", "/training/jobs", { query: q as Query }),
    get: (id: string) => request<Job>("GET", `/training/jobs/${id}`),
    cancel: (id: string, force = false) => request<Job>("POST", `/training/jobs/${id}/cancel`, { query: { force } }),
    retry: (id: string) => request<Job>("POST", `/training/jobs/${id}/retry`),
    remove: (id: string) => request<void>("DELETE", `/training/jobs/${id}`),
    logs: (id: string, offset = 0) => request<LogsResponse>("GET", `/training/jobs/${id}/logs`, { query: { offset } }),
    metrics: (id: string) => request<{ history: MetricPoint[] }>("GET", `/training/jobs/${id}/metrics`),
    checkpoints: (id: string) => request<Checkpoint[]>("GET", `/training/jobs/${id}/checkpoints`),
  },

  models: {
    list: (q: { project_id?: string; family?: TaskType | ""; status?: ModelStatus | "" } = {}) =>
      request<ModelVersion[]>("GET", "/models", { query: q as Query }),
    get: (id: string) => request<ModelVersion>("GET", `/models/${id}`),
    update: (id: string, body: { name?: string; status?: ModelStatus }) =>
      request<ModelVersion>("PATCH", `/models/${id}`, { body }),
    remove: (id: string) => request<void>("DELETE", `/models/${id}`),
    promote: (id: string) => request<ModelVersion>("POST", `/models/${id}/promote`),
    compare: (ids: string[]) => request<CompareResponse>("GET", "/models/compare", { query: { ids } }),
    export: (id: string, format: string, options: Record<string, unknown> = {}) =>
      request<ModelExport>("POST", `/models/${id}/export`, { body: { format, options } }),
    exports: (id: string) => request<ModelExport[]>("GET", `/models/${id}/exports`),
    artifacts: (id: string) => request<Artifact[]>("GET", `/models/${id}/artifacts`),
  },

  exports: {
    get: (id: string) => request<ModelExport>("GET", `/exports/${id}`),
    downloadUrl: (id: string) => apiUrl(`/exports/${id}/download`),
  },
};

export type Api = typeof api;
