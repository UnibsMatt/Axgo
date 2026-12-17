import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { CheckCircle2, Download, FileJson, PackageOpen, XCircle } from "lucide-react";
import { useState } from "react";
import { Badge, Button, EmptyState, JsonView, Modal, Spinner, StatusBadge, Table, td, th } from "@/components/ui";
import { api, apiUrl } from "@/services/api";
import { formatBytes, formatDate, formatMetric } from "@/services/format";
import { qk } from "@/services/queryKeys";
import { toast } from "@/stores/toast";
import type { ModelExport, ModelVersion } from "@/types/api";

const ACTIVE = new Set(["pending", "running"]);

/** Export triggers + export list for one model version (used by Model detail and Export Center). */
export function ExportsSection({ model, compact }: { model: ModelVersion; compact?: boolean }) {
  const qc = useQueryClient();
  const exports = useQuery({
    queryKey: qk.modelExports(model.id),
    queryFn: () => api.models.exports(model.id),
    initialData: model.exports,
    refetchInterval: (q) => (q.state.data?.some((e) => ACTIVE.has(e.status)) ? 3000 : false),
  });
  const [manifest, setManifest] = useState<ModelExport | null>(null);
  const trigger = useMutation({
    mutationFn: (format: string) => api.models.export(model.id, format),
    onSuccess: (e) => {
      toast.info(`Export to ${e.format} started`);
      qc.setQueryData<ModelExport[]>(qk.modelExports(model.id), (old) => [e, ...(old ?? []).filter((x) => x.id !== e.id)]);
      qc.invalidateQueries({ queryKey: qk.jobsAll });
    },
  });
  const list = exports.data ?? [];

  return (
    <div>
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <span className="text-sm text-slate-600">Export to:</span>
        {model.supported_export_formats.length === 0 && <span className="text-sm text-slate-400">no export formats declared by this model</span>}
        {model.supported_export_formats.map((f) => {
          const done = list.some((e) => e.format === f && e.status === "completed");
          const running = list.some((e) => e.format === f && ACTIVE.has(e.status));
          return (
            <Button key={f} size="sm" variant={done ? "secondary" : "primary"} loading={running || (trigger.isPending && trigger.variables === f)} onClick={() => trigger.mutate(f)} aria-label={`Export ${f}`}>
              <PackageOpen className="h-3.5 w-3.5" /> {f}
              {f === "onnx" && <Badge color="green" className="ml-1">standard</Badge>}
              {done && <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600" />}
            </Button>
          );
        })}
      </div>
      {exports.isLoading ? (
        <Spinner />
      ) : list.length === 0 ? (
        !compact && <EmptyState title="No exports yet" description="Exported packages contain the model file plus a manifest.json that vision-runtime loads directly." />
      ) : (
        <Table>
          <thead>
            <tr>
              <th className={th}>Format</th>
              <th className={th}>Status</th>
              <th className={th}>Validation</th>
              <th className={th}>Files</th>
              <th className={th}>Created</th>
              <th className={th} />
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {list.map((e) => (
              <tr key={e.id}>
                <td className={`${td} font-medium`}>{e.format}</td>
                <td className={td}>
                  <StatusBadge status={e.status} />
                  {e.error && <div className="mt-1 max-w-xs text-xs text-rose-700">{e.error}</div>}
                </td>
                <td className={td}>
                  <ValidationSummary exp={e} />
                </td>
                <td className={`${td} text-xs`}>
                  {e.files.map((f) => (
                    <div key={f.name}>
                      {f.name} <span className="text-slate-400">{formatBytes(f.size_bytes)}</span>
                    </div>
                  ))}
                </td>
                <td className={`${td} text-xs`}>{formatDate(e.created_at)}</td>
                <td className={td}>
                  <div className="flex gap-1">
                    {e.manifest && (
                      <Button size="sm" variant="ghost" onClick={() => setManifest(e)} aria-label="View manifest">
                        <FileJson className="h-3.5 w-3.5" /> manifest
                      </Button>
                    )}
                    {e.status === "completed" && e.download_url && (
                      <a href={apiUrl(e.download_url)}>
                        <Button size="sm">
                          <Download className="h-3.5 w-3.5" /> ZIP
                        </Button>
                      </a>
                    )}
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </Table>
      )}
      <Modal open={!!manifest} onClose={() => setManifest(null)} title={`Manifest · ${manifest?.format ?? ""}`} wide>
        {manifest && (
          <div className="space-y-3">
            {manifest.validation && (
              <div>
                <div className="mb-1 text-sm font-medium">Validation</div>
                <ValidationChecks exp={manifest} />
              </div>
            )}
            <JsonView value={manifest.manifest} className="max-h-[60vh]" />
            <p className="text-xs text-slate-500">
              Load with <code>vision_runtime.VisionModel.load("./model_export")</code> after unzipping.
            </p>
          </div>
        )}
      </Modal>
    </div>
  );
}

function ValidationSummary({ exp }: { exp: ModelExport }) {
  const checks = exp.validation?.checks ?? [];
  if (!exp.validation) return <span className="text-xs text-slate-400">—</span>;
  const failed = checks.filter((c) => !c.passed).length;
  return (
    <div className="text-xs">
      {failed === 0 ? (
        <span className="flex items-center gap-1 text-emerald-700">
          <CheckCircle2 className="h-3.5 w-3.5" /> {checks.length} checks passed
        </span>
      ) : (
        <span className="flex items-center gap-1 text-rose-700">
          <XCircle className="h-3.5 w-3.5" /> {failed} of {checks.length} failed
        </span>
      )}
      {typeof exp.validation.max_abs_diff === "number" && <div className="text-slate-500">max |Δ| {formatMetric(exp.validation.max_abs_diff)}</div>}
    </div>
  );
}

function ValidationChecks({ exp }: { exp: ModelExport }) {
  const checks = exp.validation?.checks ?? [];
  if (!checks.length) return <JsonView value={exp.validation} />;
  return (
    <ul className="space-y-1 text-sm">
      {checks.map((c) => (
        <li key={c.name} className="flex items-start gap-2">
          {c.passed ? <CheckCircle2 className="mt-0.5 h-4 w-4 text-emerald-600" /> : <XCircle className="mt-0.5 h-4 w-4 text-rose-600" />}
          <span>
            <b>{c.name}</b> {c.message && <span className="text-slate-600">— {c.message}</span>}
          </span>
        </li>
      ))}
    </ul>
  );
}
