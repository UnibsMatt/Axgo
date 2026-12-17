import { useMutation, useQuery } from "@tanstack/react-query";
import clsx from "clsx";
import { AlertTriangle, Check, CheckCircle2, Cpu, XCircle } from "lucide-react";
import { useEffect, useMemo, useState, type ReactNode } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { initialValues, SchemaForm, validate, type Errors, type Values } from "@/components/schema-form";
import { Badge, Button, Card, EmptyState, ErrorState, Field, Input, JsonView, Notice, PageHeader, Select, Spinner } from "@/components/ui";
import { api } from "@/services/api";
import { qk } from "@/services/queryKeys";
import { toast } from "@/stores/toast";
import type { HardwareResponse, ModelDescriptor, TrainingRequest, ValidationResult } from "@/types/api";
import { CreateVersionButton } from "@/features/datasets/DatasetPanels";

export const STEPS = ["Project", "Dataset", "Architecture", "Parameters", "Hardware", "Export", "Review"] as const;

export function TrainingWizard() {
  const navigate = useNavigate();
  const [params] = useSearchParams();
  const [step, setStep] = useState(0);
  const [projectId, setProjectId] = useState(params.get("project") ?? "");
  const [datasetId, setDatasetId] = useState(params.get("dataset") ?? "");
  const [versionId, setVersionId] = useState("");
  const [archName, setArchName] = useState("");
  const [config, setConfig] = useState<Values>({});
  const [configErrors, setConfigErrors] = useState<Errors>({});
  const [device, setDevice] = useState("auto");
  const [exportFormats, setExportFormats] = useState<string[]>([]);
  const [modelName, setModelName] = useState("");
  const [validation, setValidation] = useState<ValidationResult | null>(null);

  const projects = useQuery({ queryKey: qk.projects, queryFn: api.projects.list });
  const project = projects.data?.find((p) => p.id === projectId);
  const family = project?.task_type;
  const datasets = useQuery({ queryKey: qk.datasets(projectId), queryFn: () => api.datasets.list(projectId), enabled: !!projectId });
  const versions = useQuery({ queryKey: qk.versions(datasetId), queryFn: () => api.datasets.versions(datasetId), enabled: !!datasetId });
  const registry = useQuery({ queryKey: qk.registry(family), queryFn: () => api.registry.list(family), enabled: !!family });
  const hardware = useQuery({ queryKey: qk.hardware, queryFn: api.hardware });
  const descriptor = registry.data?.find((m) => m.name === archName);

  // defaults when the architecture changes
  useEffect(() => {
    if (!descriptor) return;
    setConfig(initialValues(descriptor.config_schema, descriptor.default_config));
    setConfigErrors({});
    setExportFormats(descriptor.export_formats.includes(descriptor.default_export_format) ? [descriptor.default_export_format] : []);
    setModelName((n) => n || descriptor.name);
  }, [descriptor]);
  useEffect(() => {
    if (versions.data && versions.data.length && !versions.data.some((v) => v.id === versionId)) setVersionId(versions.data[0].id);
  }, [versions.data, versionId]);

  const request: TrainingRequest | null =
    project && versionId && descriptor
      ? {
          project_id: project.id,
          dataset_version_id: versionId,
          family: project.task_type,
          architecture: descriptor.name,
          name: modelName || descriptor.name,
          params: config,
          hardware: { device },
          export_formats: exportFormats,
        }
      : null;

  const validateReq = useMutation({
    mutationFn: (req: TrainingRequest) => api.training.validate(req),
    onSuccess: setValidation,
    onError: (e) => {
      setValidation(null);
      toast.error(e);
    },
  });
  const start = useMutation({
    mutationFn: (req: TrainingRequest) => api.training.create(req),
    onSuccess: (job) => {
      toast.success("Training job submitted");
      navigate(`/jobs/${job.id}`);
    },
  });

  const canNext = [
    !!project,
    !!versionId,
    !!descriptor && descriptor.availability.available,
    Object.keys(configErrors).length === 0,
    !!device,
    true,
    !!validation?.valid,
  ][step];

  const next = () => {
    if (step === 3 && descriptor) {
      const errs = validate(descriptor.config_schema, config);
      setConfigErrors(errs);
      if (Object.keys(errs).length) return;
    }
    const target = Math.min(step + 1, STEPS.length - 1);
    if (target === 6 && request) {
      setValidation(null);
      validateReq.mutate(request);
    }
    setStep(target);
  };

  return (
    <div>
      <PageHeader title="Train a model" subtitle="Configuration forms are generated from each model plugin's schema" />
      <ol className="mb-5 flex flex-wrap gap-1" aria-label="Wizard steps">
        {STEPS.map((s, i) => (
          <li key={s}>
            <button
              type="button"
              onClick={() => i < step && setStep(i)}
              aria-current={i === step ? "step" : undefined}
              className={clsx(
                "flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-medium",
                i === step ? "bg-indigo-600 text-white" : i < step ? "bg-indigo-100 text-indigo-800 hover:bg-indigo-200" : "bg-slate-100 text-slate-500",
              )}
            >
              {i < step ? <Check className="h-3 w-3" /> : <span>{i + 1}</span>} {s}
            </button>
          </li>
        ))}
      </ol>

      <Card>
        {step === 0 && (
          <div className="max-w-lg space-y-3">
            {projects.isLoading && <Spinner />}
            {projects.data?.length === 0 && <EmptyState title="No projects" description="Create a project first." />}
            <Field label="Project">
              <Select
                value={projectId}
                aria-label="Project"
                onChange={(e) => {
                  setProjectId(e.target.value);
                  setDatasetId("");
                  setVersionId("");
                  setArchName("");
                }}
              >
                <option value="">Select a project…</option>
                {projects.data?.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name} ({p.task_type})
                  </option>
                ))}
              </Select>
            </Field>
            {project && <Notice tone="info">Model family: <b>{project.task_type}</b>{project.multi_label && " (multi-label)"}</Notice>}
          </div>
        )}

        {step === 1 && (
          <div className="max-w-xl space-y-3">
            <Field label="Dataset">
              <Select
                value={datasetId}
                aria-label="Dataset"
                onChange={(e) => {
                  setDatasetId(e.target.value);
                  setVersionId("");
                }}
              >
                <option value="">Select a dataset…</option>
                {datasets.data?.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name} ({d.item_count} images)
                  </option>
                ))}
              </Select>
            </Field>
            {datasetId && (
              <>
                <Field label="Dataset version" hint="Training always uses an immutable snapshot">
                  <Select value={versionId} onChange={(e) => setVersionId(e.target.value)} aria-label="Dataset version">
                    {(versions.data ?? []).length === 0 && <option value="">No versions — create one below</option>}
                    {versions.data?.map((v) => (
                      <option key={v.id} value={v.id}>
                        v{v.version} · {v.item_count} images · {v.stats?.annotated ?? "?"} annotated {v.note && `· ${v.note}`}
                      </option>
                    ))}
                  </Select>
                </Field>
                <div>
                  <div className="mb-1 text-xs font-medium text-slate-600">Snapshot current annotations as a new version</div>
                  <CreateVersionButton datasetId={datasetId} size="sm" onCreated={setVersionId} />
                </div>
              </>
            )}
          </div>
        )}

        {step === 2 && (
          <div>
            <div className="mb-3 text-sm text-slate-600">
              Family: <Badge color="indigo">{family}</Badge>
            </div>
            {registry.isLoading && <Spinner />}
            {registry.isError && <ErrorState error={registry.error} />}
            {registry.data?.length === 0 && <EmptyState title="No models registered for this family" />}
            <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
              {registry.data?.map((m) => (
                <ArchitectureCard key={m.key} model={m} selected={m.name === archName} onSelect={() => setArchName(m.name)} />
              ))}
            </div>
          </div>
        )}

        {step === 3 && descriptor && (
          <div>
            <div className="mb-3 flex items-center justify-between">
              <div className="text-sm text-slate-600">
                Parameters for <b>{descriptor.display_name}</b>
              </div>
              <Button size="sm" variant="ghost" onClick={() => setConfig(initialValues(descriptor.config_schema, descriptor.default_config))}>
                Reset to defaults
              </Button>
            </div>
            <SchemaForm
              schema={descriptor.config_schema}
              value={config}
              errors={configErrors}
              onChange={(v) => {
                setConfig(v);
                if (Object.keys(configErrors).length) setConfigErrors(validate(descriptor.config_schema, v));
              }}
            />
          </div>
        )}

        {step === 4 && descriptor && (
          <HardwareStep descriptor={descriptor} device={device} setDevice={setDevice} hardware={hardware.data} loading={hardware.isLoading} />
        )}

        {step === 5 && descriptor && (
          <div className="max-w-xl space-y-4">
            <Field label="Model name (registry)">
              <Input value={modelName} onChange={(e) => setModelName(e.target.value)} />
            </Field>
            <div>
              <div className="mb-1 text-sm font-medium text-slate-700">Export automatically after training</div>
              <div className="space-y-1">
                {descriptor.export_formats.map((f) => (
                  <label key={f} className="flex items-center gap-2 text-sm">
                    <input type="checkbox" checked={exportFormats.includes(f)} onChange={(e) => setExportFormats((cur) => (e.target.checked ? [...cur, f] : cur.filter((x) => x !== f)))} />
                    {f}
                    {f === descriptor.default_export_format && <Badge color="green">recommended</Badge>}
                  </label>
                ))}
              </div>
              <p className="mt-1 text-xs text-slate-500">You can also export later from the Export Center.</p>
            </div>
          </div>
        )}

        {step === 6 && request && (
          <div className="space-y-4" data-testid="review-step">
            <div className="grid grid-cols-1 gap-3 text-sm md:grid-cols-3">
              <Summary label="Project" value={project?.name} />
              <Summary label="Dataset version" value={versions.data?.find((v) => v.id === versionId) ? `v${versions.data.find((v) => v.id === versionId)!.version}` : versionId} />
              <Summary label="Architecture" value={`${descriptor?.display_name} (${family})`} />
              <Summary label="Device" value={device} />
              <Summary label="Model name" value={request.name} />
              <Summary label="Exports" value={exportFormats.join(", ") || "none"} />
            </div>
            {validateReq.isPending && <Spinner label="Validating configuration and dataset…" />}
            {validation && (
              <div className="space-y-2">
                {validation.valid ? (
                  <Notice tone="info">
                    <CheckCircle2 className="mr-1 inline h-4 w-4 text-emerald-600" /> Configuration is valid. {validation.device?.message}
                  </Notice>
                ) : (
                  <Notice tone="warning">
                    <XCircle className="mr-1 inline h-4 w-4 text-rose-600" /> Configuration has blocking issues.
                  </Notice>
                )}
                {validation.issues.length > 0 && (
                  <ul className="space-y-1 text-sm">
                    {validation.issues.map((i, k) => (
                      <li key={k} className={clsx("flex items-start gap-2", i.severity === "error" ? "text-rose-700" : "text-amber-700")}>
                        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" /> <span>{i.message}</span>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            )}
            <details>
              <summary className="cursor-pointer text-sm text-slate-600">Full request</summary>
              <JsonView value={{ ...request, params: validation?.params ?? request.params }} className="mt-2" />
            </details>
          </div>
        )}

        <div className="mt-6 flex justify-between border-t border-slate-100 pt-4">
          <Button onClick={() => setStep((s) => Math.max(0, s - 1))} disabled={step === 0}>
            Back
          </Button>
          {step < STEPS.length - 1 ? (
            <Button variant="primary" onClick={next} disabled={!canNext}>
              Next
            </Button>
          ) : (
            <div className="flex gap-2">
              <Button onClick={() => request && validateReq.mutate(request)} loading={validateReq.isPending}>
                Re-validate
              </Button>
              <Button variant="primary" disabled={!validation?.valid || !request} loading={start.isPending} onClick={() => request && start.mutate({ ...request, params: validation?.params ?? request.params })}>
                Start training
              </Button>
            </div>
          )}
        </div>
      </Card>
    </div>
  );
}

function Summary({ label, value }: { label: string; value: ReactNode }) {
  return (
    <div className="rounded-md bg-slate-50 p-2">
      <div className="text-xs text-slate-500">{label}</div>
      <div className="font-medium text-slate-900">{value ?? "—"}</div>
    </div>
  );
}

function ArchitectureCard({ model, selected, onSelect }: { model: ModelDescriptor; selected: boolean; onSelect: () => void }) {
  const avail = model.availability.available;
  const c = model.capabilities;
  return (
    <button
      type="button"
      disabled={!avail}
      onClick={onSelect}
      aria-pressed={selected}
      data-testid={`arch-${model.name}`}
      className={clsx(
        "rounded-lg border p-3 text-left transition",
        selected ? "border-indigo-500 ring-2 ring-indigo-200" : "border-slate-200 hover:border-indigo-300",
        !avail && "cursor-not-allowed opacity-60 hover:border-slate-200",
      )}
    >
      <div className="flex items-center justify-between gap-2">
        <span className="font-semibold text-slate-900">{model.display_name}</span>
        <Badge color={avail ? "green" : "red"}>{avail ? model.framework : "unavailable"}</Badge>
      </div>
      <p className="mt-1 text-xs text-slate-600">{model.description}</p>
      {!avail && <p className="mt-1 text-xs text-rose-700">{model.availability.reason}</p>}
      <div className="mt-2 flex flex-wrap gap-1">
        {c.supports_pretrained && <Badge>pretrained</Badge>}
        {c.supports_early_stopping && <Badge>early stopping</Badge>}
        {c.supports_mixed_precision && <Badge>AMP</Badge>}
        {!c.cpu_feasible && <Badge color="amber">GPU recommended</Badge>}
        <Badge color="blue">~{c.estimated_vram_mb} MB VRAM</Badge>
        {model.export_formats.map((f) => (
          <Badge key={f} color="violet">
            {f}
          </Badge>
        ))}
        {model.tags.map((t) => (
          <Badge key={t}>{t}</Badge>
        ))}
      </div>
    </button>
  );
}

function HardwareStep({ descriptor, device, setDevice, hardware, loading }: { descriptor: ModelDescriptor; device: string; setDevice: (d: string) => void; hardware?: HardwareResponse; loading: boolean }) {
  const gpus = useMemo(() => hardware?.workers.flatMap((w) => w.hardware.gpus.map((g) => ({ ...g, worker: w.name }))) ?? [], [hardware]);
  const options = hardware?.summary.device_options ?? ["auto", "cpu"];
  const selectedGpu = device.startsWith("cuda") ? gpus.find((g) => `cuda:${g.index}` === device) ?? gpus[0] : device === "auto" ? gpus[0] : undefined;
  const vram = descriptor.capabilities.estimated_vram_mb;
  if (loading) return <Spinner />;
  return (
    <div className="max-w-2xl space-y-3">
      <Field label="Device">
        <Select value={device} onChange={(e) => setDevice(e.target.value)} aria-label="Device">
          {options.map((o) => (
            <option key={o} value={o}>
              {o === "auto" ? "auto (GPU if available)" : o}
            </option>
          ))}
        </Select>
      </Field>
      {hardware && <Notice tone="info"><Cpu className="mr-1 inline h-4 w-4" />{hardware.summary.message}</Notice>}
      {!hardware?.summary.gpu_available && (
        <Notice tone="warning">
          No GPU available — training will run on CPU.
          {!descriptor.capabilities.cpu_feasible && " This architecture is very slow on CPU; consider a lighter model."}
        </Notice>
      )}
      {device === "cpu" && hardware?.summary.gpu_available && <Notice tone="warning">A GPU is available but CPU was selected; training will be slower.</Notice>}
      {selectedGpu && (
        <div className="rounded-md border border-slate-200 p-3 text-sm">
          <div className="font-medium">
            {selectedGpu.name} <span className="text-xs text-slate-500">on {selectedGpu.worker}</span>
          </div>
          <div className="mt-1 text-slate-600">
            Estimated need ~{vram} MB · free {selectedGpu.memory_free_mb} MB of {selectedGpu.memory_total_mb} MB
          </div>
          {selectedGpu.memory_free_mb < vram && (
            <p className="mt-1 text-xs text-amber-700">Free VRAM is below the estimate; the job will wait until enough memory is free (or reduce batch size / image size).</p>
          )}
        </div>
      )}
    </div>
  );
}
