// Types mirroring docs/api.md (REST contract /api/v1).

export type TaskType = "classification" | "anomaly" | "segmentation";
export type Split = "train" | "val" | "test" | "unassigned";
export type JobStatus = "queued" | "pending" | "running" | "completed" | "failed" | "cancelled";
export type JobKind = "train" | "export";
export type AnnotationStatus = "unannotated" | "annotated" | "partial";
export type AnomalyLabel = "normal" | "anomalous";
export type ModelStatus = "staged" | "production" | "archived";
export type ExportStatus = "pending" | "running" | "completed" | "failed";

export interface Page<T> {
  items: T[];
  total: number;
  offset: number;
  limit: number;
}

export interface ApiErrorBody {
  error: { code: string; message: string; details?: unknown };
}

// ---------------- health / hardware ----------------
export interface Health {
  status: string;
  version: string;
  database: string;
  redis: string;
  queue: string;
}

export interface GpuInfo {
  index: number;
  name: string;
  memory_total_mb: number;
  memory_used_mb: number;
  memory_free_mb: number;
  utilization_percent: number | null;
  compute_capability: string | null;
  temperature_c: number | null;
}

export interface HardwareInfo {
  hostname: string;
  os: string;
  platform: string;
  python_version: string;
  cpu: { model: string | null; physical_cores: number | null; logical_cores: number | null };
  memory: { total_bytes: number };
  torch: {
    installed: boolean;
    version?: string | null;
    cuda_available?: boolean;
    cuda_version?: string | null;
    cudnn_version?: string | null;
  };
  gpus: GpuInfo[];
  onnxruntime: { installed: boolean; version?: string | null; providers?: string[] };
}

export interface PluginAvailability {
  available: boolean;
  reason: string | null;
}

export interface WorkerInfo {
  name: string;
  hostname: string;
  last_seen: string;
  status: "online" | "stale";
  concurrency: number;
  active_jobs: string[];
  hardware: HardwareInfo;
  plugins: Record<string, PluginAvailability>;
}

export interface HardwareResponse {
  api: HardwareInfo;
  workers: WorkerInfo[];
  summary: { gpu_available: boolean; gpu_count: number; device_options: string[]; message: string };
}

// ---------------- monitoring ----------------
export interface Overview {
  projects: number;
  datasets: number;
  images: number;
  models: number;
  exports: number;
  jobs: Record<"total" | JobStatus, number>;
}

export interface SystemStats {
  timestamp: string;
  cpu_percent: number;
  memory: { total_bytes: number; used_bytes: number; percent: number };
  disk: { total_bytes: number; used_bytes: number; free_bytes: number; percent: number };
  storage: { backend: string; root: string; used_bytes: number };
  queue: { backend: string; length: number; active: number };
  workers_online: number;
}

export interface GpuStat {
  worker: string;
  index: number;
  name: string;
  utilization_percent: number | null;
  memory_used_mb: number;
  memory_total_mb: number;
  temperature_c: number | null;
}

export interface GpuStats {
  timestamp: string;
  gpus: GpuStat[];
}

// ---------------- projects ----------------
export interface ProjectStats {
  datasets: number;
  images: number;
  annotated: number;
  classes: number;
  jobs: number;
  models: number;
}

export interface Project {
  id: string;
  name: string;
  description: string;
  task_type: TaskType;
  multi_label: boolean;
  metadata: Record<string, unknown>;
  created_at: string;
  updated_at: string;
  stats?: ProjectStats;
}

export interface ProjectCreate {
  name: string;
  description?: string;
  task_type: TaskType;
  multi_label?: boolean;
  metadata?: Record<string, unknown>;
}

export interface LabelClass {
  id: string;
  project_id: string;
  name: string;
  color: string;
  index: number;
  description: string;
}

// ---------------- datasets ----------------
export interface DatasetStats {
  total: number;
  annotated: number;
  unannotated: number;
  per_split: Record<Split, number>;
  per_class: Record<string, number>;
  per_anomaly_label: Record<string, number>;
  per_defect_category: Record<string, number>;
  with_masks: number;
  image_size: {
    min_width: number | null;
    max_width: number | null;
    min_height: number | null;
    max_height: number | null;
  };
}

export interface DatasetVersion {
  id: string;
  dataset_id: string;
  version: number;
  note: string;
  item_count: number;
  stats: DatasetStats;
  created_at: string;
}

export interface Dataset {
  id: string;
  project_id: string;
  name: string;
  description: string;
  created_at: string;
  item_count: number;
  stats: DatasetStats | null;
  latest_version: DatasetVersion | null;
}

export type ImportFormat = "auto" | "images" | "imagefolder" | "anomalib_folder" | "segmentation_pairs";
export type ExportDatasetFormat = "imagefolder" | "anomalib_folder" | "segmentation_pairs" | "manifest";

export interface UploadReport {
  added: number;
  duplicates: number;
  skipped: { name: string; reason: string }[];
  labels_created: string[];
  annotations_imported: number;
}

export interface Annotation {
  id: string;
  item_id: string;
  dataset_id: string;
  status: AnnotationStatus;
  labels: string[];
  anomaly_label: AnomalyLabel | null;
  defect_category: string | null;
  has_mask: boolean;
  mask_url: string | null;
  mask_revision: number;
  updated_at: string;
}

export interface DatasetItem {
  id: string;
  dataset_id: string;
  original_name: string;
  width: number;
  height: number;
  size_bytes: number;
  split: Split;
  created_at: string;
  image_url: string;
  thumbnail_url: string;
  annotation: Annotation | null;
}

export interface ImageQuery {
  offset?: number;
  limit?: number;
  split?: Split | "";
  class_id?: string;
  status?: AnnotationStatus | "";
  anomaly_label?: AnomalyLabel | "none" | "";
  search?: string;
}

export interface SplitRequest {
  train: number;
  val: number;
  test: number;
  seed: number;
  only_unassigned: boolean;
  stratify: boolean;
}

export interface AnnotationUpsert {
  item_id: string;
  labels?: string[];
  anomaly_label?: AnomalyLabel | null;
  defect_category?: string | null;
  status?: AnnotationStatus;
}

export interface BulkAnnotation {
  item_ids: string[];
  labels?: string[];
  mode: "set" | "add" | "remove";
  anomaly_label?: AnomalyLabel | null;
  status?: AnnotationStatus;
}

// ---------------- model plugins ----------------
export interface JsonSchema {
  type?: string | string[];
  title?: string;
  description?: string;
  default?: unknown;
  enum?: unknown[];
  const?: unknown;
  minimum?: number;
  maximum?: number;
  exclusiveMinimum?: number;
  exclusiveMaximum?: number;
  multipleOf?: number;
  minLength?: number;
  maxLength?: number;
  pattern?: string;
  properties?: Record<string, JsonSchema>;
  required?: string[];
  items?: JsonSchema;
  $ref?: string;
  $defs?: Record<string, JsonSchema>;
  definitions?: Record<string, JsonSchema>;
  allOf?: JsonSchema[];
  anyOf?: JsonSchema[];
  oneOf?: JsonSchema[];
  ui_group?: string;
  [key: string]: unknown;
}

export interface ModelDescriptor {
  key: string;
  family: TaskType;
  name: string;
  display_name: string;
  framework: string;
  description: string;
  tasks: string[];
  tags: string[];
  export_formats: string[];
  default_export_format: string;
  dataset_requirements: {
    task: TaskType;
    min_images: number;
    min_images_per_class: number;
    min_classes: number;
    requires_masks: boolean;
    supports_masks: boolean;
    requires_normal_images: boolean;
    supports_multi_label: boolean;
    notes: string;
  };
  capabilities: {
    supports_cpu: boolean;
    supports_gpu: boolean;
    epoch_based: boolean;
    supports_early_stopping: boolean;
    supports_pretrained: boolean;
    supports_mixed_precision: boolean;
    supports_cancellation: boolean;
    estimated_vram_mb: number;
    cpu_feasible: boolean;
    notes: string;
  };
  evaluation_metrics: string[];
  input_spec: Record<string, unknown>;
  output_spec: Record<string, unknown>[];
  availability: PluginAvailability;
  config_schema: JsonSchema;
  default_config: Record<string, unknown>;
}

// ---------------- training ----------------
export interface TrainingRequest {
  project_id: string;
  dataset_version_id: string;
  family: TaskType;
  architecture: string;
  name?: string;
  params: Record<string, unknown>;
  hardware: { device: string };
  export_formats: string[];
}

export interface Issue {
  severity: "error" | "warning";
  message: string;
  code: string;
}

export interface ValidationResult {
  valid: boolean;
  issues: Issue[];
  params: Record<string, unknown>;
  device: { requested: string; resolved_hint: string; message: string };
}

export interface JobProgress {
  epoch?: number | null;
  total_epochs?: number | null;
  step?: number | null;
  total_steps?: number | null;
  percent?: number | null;
  message?: string | null;
}

export interface Job {
  id: string;
  project_id: string;
  kind: JobKind;
  status: JobStatus;
  family: TaskType;
  architecture: string;
  name: string;
  dataset_version_id: string | null;
  config: { params?: Record<string, unknown>; hardware?: { device?: string }; export_formats?: string[] };
  device: string | null;
  worker: string | null;
  progress: JobProgress;
  latest_metrics: Record<string, number>;
  error: string | null;
  cancel_requested: boolean;
  retry_of: string | null;
  model_id: string | null;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  duration_s: number | null;
  resources: Record<string, number>;
}

export interface MetricPoint {
  epoch: number | null;
  step: number | null;
  phase: string;
  values: Record<string, number>;
  timestamp: string;
}

export interface LogsResponse {
  lines: string[];
  next_offset: number;
}

export interface Checkpoint {
  name: string;
  size_bytes: number;
  epoch: number | null;
  metadata: Record<string, unknown>;
  created_at: string;
}

// ---------------- models / exports ----------------
export interface ValidationCheck {
  name: string;
  passed: boolean;
  message: string;
}

export interface ModelExport {
  id: string;
  model_id: string;
  format: string;
  status: ExportStatus;
  job_id: string | null;
  manifest: Record<string, unknown> | null;
  validation: { checks?: ValidationCheck[]; max_abs_diff?: number | null; [k: string]: unknown } | null;
  error: string | null;
  created_at: string;
  download_url: string | null;
  files: { name: string; size_bytes: number }[];
}

export interface Evaluation {
  split: string;
  metrics: Record<string, number>;
  details: Record<string, unknown>;
  num_samples: number;
}

export interface ModelVersion {
  id: string;
  project_id: string;
  job_id: string | null;
  name: string;
  family: TaskType;
  architecture: string;
  framework: string;
  version: number;
  dataset_version_id: string | null;
  config: Record<string, unknown>;
  metrics: Record<string, number>;
  evaluation: Evaluation | null;
  status: ModelStatus;
  model_meta: Record<string, unknown>;
  created_at: string;
  artifact_prefix: string;
  supported_export_formats: string[];
  exports: ModelExport[];
}

export interface Artifact {
  key: string;
  name: string;
  size_bytes: number;
  download_url: string;
}

export interface CompareResponse {
  models: ModelVersion[];
  metric_keys: string[];
}

// ---------------- SSE ----------------
export type StreamEvent =
  | { type: "job.status"; data: Job }
  | { type: "job.progress"; data: { job_id: string; progress: JobProgress } }
  | { type: "job.metrics"; data: { job_id: string; epoch: number | null; step: number | null; phase: string; values: Record<string, number>; timestamp: string } }
  | { type: "job.log"; data: { job_id: string; line: string; level: string; timestamp: string } }
  | { type: "job.checkpoint"; data: { job_id: string; name: string; epoch: number | null; metadata: Record<string, unknown> } }
  | { type: "export.status"; data: ModelExport }
  | { type: "heartbeat"; data: { timestamp: string } };
