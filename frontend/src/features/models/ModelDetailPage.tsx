import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Archive, Download, Star, Trash2 } from "lucide-react";
import { useState, type ReactNode } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { Button, Card, ConfirmDialog, ErrorState, JsonView, PageHeader, Spinner, StatusBadge, Table, td, th } from "@/components/ui";
import { api, apiUrl } from "@/services/api";
import { formatBytes, formatDate, formatMetric, humanize } from "@/services/format";
import { qk } from "@/services/queryKeys";
import { toast } from "@/stores/toast";
import type { Evaluation } from "@/types/api";
import { ExportsSection } from "@/features/exports/ExportsSection";

export function ModelDetailPage() {
  const { modelId = "" } = useParams();
  const qc = useQueryClient();
  const navigate = useNavigate();
  const model = useQuery({ queryKey: qk.model(modelId), queryFn: () => api.models.get(modelId) });
  const artifacts = useQuery({ queryKey: qk.modelArtifacts(modelId), queryFn: () => api.models.artifacts(modelId) });
  const [confirmDelete, setConfirmDelete] = useState(false);
  const refresh = () => {
    qc.invalidateQueries({ queryKey: qk.model(modelId) });
    qc.invalidateQueries({ queryKey: qk.modelsAll });
  };
  const promote = useMutation({
    mutationFn: () => api.models.promote(modelId),
    onSuccess: () => {
      toast.success("Promoted to production");
      refresh();
    },
  });
  const archive = useMutation({
    mutationFn: () => api.models.update(modelId, { status: model.data?.status === "archived" ? "staged" : "archived" }),
    onSuccess: refresh,
  });
  const remove = useMutation({
    mutationFn: () => api.models.remove(modelId),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: qk.modelsAll });
      navigate("/models");
    },
  });

  if (model.isLoading) return <Spinner />;
  if (model.isError) return <ErrorState error={model.error} onRetry={() => model.refetch()} />;
  const m = model.data!;

  return (
    <div>
      <PageHeader
        title={
          <span className="flex items-center gap-2">
            {m.name} v{m.version} <StatusBadge status={m.status} />
          </span>
        }
        subtitle={`${m.family}/${m.architecture} · ${m.framework} · created ${formatDate(m.created_at)}`}
        actions={
          <>
            {m.status !== "production" && (
              <Button variant="primary" onClick={() => promote.mutate()} loading={promote.isPending}>
                <Star className="h-4 w-4" /> Promote
              </Button>
            )}
            <Button onClick={() => archive.mutate()} loading={archive.isPending}>
              <Archive className="h-4 w-4" /> {m.status === "archived" ? "Unarchive" : "Archive"}
            </Button>
            <Button variant="danger" onClick={() => setConfirmDelete(true)}>
              <Trash2 className="h-4 w-4" /> Delete
            </Button>
          </>
        }
      />

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
        <Card title="Details">
          <dl className="grid grid-cols-2 gap-x-3 gap-y-2 text-sm">
            <Item label="Family" value={m.family} />
            <Item label="Architecture" value={m.architecture} />
            <Item label="Framework" value={m.framework} />
            <Item label="Version" value={`v${m.version}`} />
            <Item label="Training job" value={m.job_id ? <Link className="text-indigo-600" to={`/jobs/${m.job_id}`}>{m.job_id.slice(0, 8)}</Link> : "—"} />
            <Item label="Dataset version" value={m.dataset_version_id?.slice(0, 8) ?? "—"} />
            <Item label="Project" value={<Link className="text-indigo-600" to={`/projects/${m.project_id}`}>open</Link>} />
            <Item label="Artifacts" value={<code className="break-all text-xs">{m.artifact_prefix}</code>} />
          </dl>
          {Array.isArray(m.model_meta?.classes) && (
            <div className="mt-3 text-sm">
              <div className="text-xs text-slate-500">Classes</div>
              <div>{(m.model_meta.classes as string[]).join(", ")}</div>
            </div>
          )}
        </Card>
        <Card title="Training metrics" className="xl:col-span-2">
          <MetricGrid metrics={m.metrics} />
        </Card>
      </div>

      <Card title={`Evaluation report${m.evaluation ? ` · ${m.evaluation.split} split (${m.evaluation.num_samples} samples)` : ""}`} className="mt-4">
        {m.evaluation ? <EvaluationReport evaluation={m.evaluation} classes={(m.model_meta?.classes as string[]) ?? []} /> : <div className="text-sm text-slate-500">No evaluation report (no test/validation split available).</div>}
      </Card>

      <Card title="Exports" className="mt-4">
        <ExportsSection model={m} />
      </Card>

      <div className="mt-4 grid grid-cols-1 gap-4 xl:grid-cols-2">
        <Card title="Artifacts">
          {artifacts.isLoading && <Spinner />}
          {artifacts.isError && <ErrorState error={artifacts.error} />}
          {artifacts.data && (
            <Table>
              <thead>
                <tr>
                  <th className={th}>File</th>
                  <th className={th}>Size</th>
                  <th className={th} />
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {artifacts.data.map((a) => (
                  <tr key={a.key}>
                    <td className={`${td} text-xs`}>{a.name}</td>
                    <td className={td}>{formatBytes(a.size_bytes)}</td>
                    <td className={td}>
                      <a href={apiUrl(a.download_url)} aria-label={`Download ${a.name}`}>
                        <Download className="h-4 w-4 text-indigo-600" />
                      </a>
                    </td>
                  </tr>
                ))}
              </tbody>
            </Table>
          )}
        </Card>
        <Card title="Training configuration">
          <JsonView value={m.config} />
        </Card>
      </div>

      <ConfirmDialog open={confirmDelete} danger title="Delete model version" message={`Delete ${m.name} v${m.version}, its checkpoints and all exports?`} confirmLabel="Delete" loading={remove.isPending} onConfirm={() => remove.mutate()} onClose={() => setConfirmDelete(false)} />
    </div>
  );
}

function Item({ label, value }: { label: string; value: ReactNode }) {
  return (
    <div>
      <dt className="text-xs text-slate-500">{label}</dt>
      <dd className="text-slate-900">{value}</dd>
    </div>
  );
}

export function MetricGrid({ metrics }: { metrics: Record<string, unknown> }) {
  const entries = Object.entries(metrics ?? {}).filter(([, v]) => typeof v === "number");
  if (!entries.length) return <div className="text-sm text-slate-500">No metrics.</div>;
  return (
    <dl className="grid grid-cols-2 gap-2 text-sm md:grid-cols-4">
      {entries.map(([k, v]) => (
        <div key={k} className="rounded bg-slate-50 p-2">
          <dt className="text-xs text-slate-500">{humanize(k)}</dt>
          <dd className="font-semibold">{formatMetric(v)}</dd>
        </div>
      ))}
    </dl>
  );
}

function EvaluationReport({ evaluation, classes }: { evaluation: Evaluation; classes: string[] }) {
  const cm = evaluation.details?.confusion_matrix as number[][] | undefined;
  const perClass = evaluation.details?.per_class as Record<string, Record<string, number | null>> | undefined;
  const otherDetails = Object.fromEntries(Object.entries(evaluation.details ?? {}).filter(([k]) => !["confusion_matrix", "per_class", "samples"].includes(k)));
  return (
    <div className="space-y-4">
      <MetricGrid metrics={evaluation.metrics} />
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        {cm && <ConfusionMatrix matrix={cm} labels={classes.length === cm.length ? classes : cm.map((_, i) => String(i))} />}
        {perClass && (
          <div>
            <div className="mb-2 text-sm font-medium">Per-class metrics</div>
            <Table>
              <thead>
                <tr>
                  <th className={th}>Class</th>
                  {Object.keys(Object.values(perClass)[0] ?? {}).map((k) => (
                    <th key={k} className={th}>
                      {k}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {Object.entries(perClass).map(([name, vals]) => (
                  <tr key={name}>
                    <td className={`${td} font-medium`}>{name}</td>
                    {Object.values(vals).map((v, i) => (
                      <td key={i} className={td}>
                        {formatMetric(v)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </Table>
          </div>
        )}
      </div>
      {Object.keys(otherDetails).length > 0 && (
        <details>
          <summary className="cursor-pointer text-sm text-slate-600">Raw report details</summary>
          <JsonView value={otherDetails} className="mt-2" />
        </details>
      )}
    </div>
  );
}

export function ConfusionMatrix({ matrix, labels }: { matrix: number[][]; labels: string[] }) {
  const max = Math.max(1, ...matrix.flat());
  return (
    <div data-testid="confusion-matrix">
      <div className="mb-2 text-sm font-medium">Confusion matrix (rows = true, columns = predicted)</div>
      <div className="overflow-auto">
        <table className="text-xs">
          <thead>
            <tr>
              <th />
              {labels.map((l) => (
                <th key={l} className="max-w-20 truncate px-1 py-1 font-medium text-slate-600" title={l}>
                  {l}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, i) => (
              <tr key={i}>
                <th className="pr-2 text-right font-medium text-slate-600">{labels[i]}</th>
                {row.map((v, j) => {
                  const a = v / max;
                  return (
                    <td key={j} className="h-10 w-12 border border-white text-center" style={{ backgroundColor: i === j ? `rgba(16,185,129,${0.1 + 0.8 * a})` : `rgba(239,68,68,${a * 0.8})`, color: a > 0.55 ? "white" : "#0f172a" }}>
                      {v}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
