import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Ban, Boxes, RotateCcw, Trash2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { Button, Card, ConfirmDialog, ErrorState, JsonView, Notice, PageHeader, ProgressBar, Spinner, StatCard, StatusBadge, Table, td, th } from "@/components/ui";
import { useEventStream } from "@/hooks/useEventStream";
import { api } from "@/services/api";
import { formatBytes, formatDate, formatDuration, formatMetric, humanize, jobDurationSeconds } from "@/services/format";
import { qk } from "@/services/queryKeys";
import { toast } from "@/stores/toast";
import type { Job, StreamEvent } from "@/types/api";
import { MetricCharts } from "./MetricCharts";

const ACTIVE = new Set(["queued", "pending", "running"]);

export function JobPage() {
  const { jobId = "" } = useParams();
  const qc = useQueryClient();
  const navigate = useNavigate();
  const job = useQuery({
    queryKey: qk.job(jobId),
    queryFn: () => api.training.get(jobId),
    refetchInterval: (q) => (q.state.data && ACTIVE.has(q.state.data.status) ? 5000 : false),
  });
  const active = !!job.data && ACTIVE.has(job.data.status);
  const metrics = useQuery({ queryKey: qk.jobMetrics(jobId), queryFn: () => api.training.metrics(jobId), refetchInterval: active ? 15000 : false });
  const checkpoints = useQuery({ queryKey: qk.jobCheckpoints(jobId), queryFn: () => api.training.checkpoints(jobId), refetchInterval: active ? 15000 : false });
  const [liveLines, setLiveLines] = useState<string[]>([]);
  const { connected } = useEventStream({
    jobId,
    enabled: !!jobId,
    onEvent: (ev: StreamEvent) => {
      if (ev.type === "job.log" && ev.data.job_id === jobId) setLiveLines((l) => [...l.slice(-500), ev.data.line]);
    },
  });
  const [confirmCancel, setConfirmCancel] = useState<null | "normal" | "force">(null);
  const [confirmDelete, setConfirmDelete] = useState(false);

  const cancel = useMutation({
    mutationFn: (force: boolean) => api.training.cancel(jobId, force),
    onSuccess: (j) => {
      qc.setQueryData(qk.job(jobId), j);
      setConfirmCancel(null);
      toast.info(j.status === "cancelled" ? "Job cancelled" : "Cancellation requested");
    },
  });
  const retry = useMutation({
    mutationFn: () => api.training.retry(jobId),
    onSuccess: (j) => {
      toast.success("Job resubmitted");
      qc.invalidateQueries({ queryKey: qk.jobsAll });
      navigate(`/jobs/${j.id}`);
    },
  });
  const remove = useMutation({
    mutationFn: () => api.training.remove(jobId),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: qk.jobsAll });
      navigate("/jobs");
    },
  });

  if (job.isLoading) return <Spinner />;
  if (job.isError) return <ErrorState error={job.error} onRetry={() => job.refetch()} />;
  const j = job.data!;
  const p = j.progress ?? {};
  const percent = p.percent ?? (j.status === "completed" ? 100 : 0);

  return (
    <div>
      <PageHeader
        title={
          <span className="flex items-center gap-2">
            {j.name || j.architecture} <StatusBadge status={j.status} />
          </span>
        }
        subtitle={
          <span>
            {j.kind} job · {j.family}/{j.architecture} ·{" "}
            <Link className="text-indigo-600" to={`/projects/${j.project_id}`}>
              project
            </Link>{" "}
            · <span className={connected ? "text-emerald-600" : "text-slate-400"}>{connected ? "live" : "polling"}</span>
          </span>
        }
        actions={
          <>
            {j.model_id && (
              <Link to={`/models/${j.model_id}`}>
                <Button variant="primary">
                  <Boxes className="h-4 w-4" /> View model
                </Button>
              </Link>
            )}
            {active && !j.cancel_requested && (
              <Button variant="danger" onClick={() => setConfirmCancel("normal")}>
                <Ban className="h-4 w-4" /> Cancel
              </Button>
            )}
            {active && j.cancel_requested && (
              <Button variant="danger" onClick={() => setConfirmCancel("force")}>
                <Ban className="h-4 w-4" /> Force stop
              </Button>
            )}
            {(j.status === "failed" || j.status === "cancelled") && (
              <Button onClick={() => retry.mutate()} loading={retry.isPending}>
                <RotateCcw className="h-4 w-4" /> Retry
              </Button>
            )}
            {!active && (
              <Button variant="ghost" onClick={() => setConfirmDelete(true)} aria-label="Delete job">
                <Trash2 className="h-4 w-4" />
              </Button>
            )}
          </>
        }
      />

      {j.cancel_requested && active && <div className="mb-3"><Notice tone="warning">Cancellation requested — the worker stops at the next batch boundary and releases GPU memory.</Notice></div>}
      {j.error && (
        <div className="mb-3">
          <ErrorState error={new Error(j.error)} />
        </div>
      )}

      <div className="grid grid-cols-2 gap-3 md:grid-cols-4 xl:grid-cols-6">
        <StatCard label="Status" value={<StatusBadge status={j.status} />} hint={p.message ?? undefined} />
        <StatCard label="Epoch" value={p.total_epochs ? `${p.epoch ?? 0} / ${p.total_epochs}` : "—"} hint={p.total_steps ? `step ${p.step ?? 0}/${p.total_steps}` : undefined} />
        <StatCard label="Duration" value={formatDuration(jobDurationSeconds(j))} hint={j.started_at ? `started ${formatDate(j.started_at)}` : `created ${formatDate(j.created_at)}`} />
        <StatCard label="Device" value={j.device ?? j.config?.hardware?.device ?? "—"} hint={j.worker ?? "not yet assigned"} />
        <StatCard label="Peak GPU mem" value={j.resources?.gpu_mem_peak_mb ? `${Math.round(j.resources.gpu_mem_peak_mb)} MB` : "—"} />
        <StatCard label="Dataset version" value={<span className="text-sm">{j.dataset_version_id?.slice(0, 8) ?? "—"}</span>} />
      </div>
      <div className="mt-3">
        <ProgressBar value={percent} color={j.status === "failed" ? "bg-rose-500" : j.status === "completed" ? "bg-emerald-500" : "bg-indigo-600"} />
        <div className="mt-1 text-xs text-slate-500">{percent.toFixed(1)}%</div>
      </div>

      {Object.keys(j.latest_metrics ?? {}).length > 0 && (
        <Card title="Latest metrics" className="mt-4">
          <dl className="grid grid-cols-2 gap-2 text-sm md:grid-cols-4 xl:grid-cols-6" data-testid="latest-metrics">
            {Object.entries(j.latest_metrics).map(([k, v]) => (
              <div key={k} className="rounded bg-slate-50 p-2">
                <dt className="text-xs text-slate-500">{humanize(k)}</dt>
                <dd className="font-semibold">{formatMetric(v)}</dd>
              </div>
            ))}
          </dl>
        </Card>
      )}

      <div className="mt-4">
        {metrics.isError ? <ErrorState error={metrics.error} /> : <MetricCharts history={metrics.data?.history ?? []} />}
      </div>

      <div className="mt-4 grid grid-cols-1 gap-4 xl:grid-cols-3">
        <div className="xl:col-span-2">
          <LogViewer jobId={jobId} active={active} liveLines={liveLines} onPolled={() => setLiveLines([])} />
        </div>
        <div className="space-y-4">
          {j.worker && <WorkerGpu worker={j.worker} active={active} />}
          <Card title="Checkpoints">
            {checkpoints.data && checkpoints.data.length === 0 ? (
              <div className="text-sm text-slate-500">No checkpoints yet.</div>
            ) : (
              <Table>
                <thead>
                  <tr>
                    <th className={th}>File</th>
                    <th className={th}>Epoch</th>
                    <th className={th}>Size</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {checkpoints.data?.map((c) => (
                    <tr key={c.name}>
                      <td className={td}>{c.name}</td>
                      <td className={td}>{c.epoch ?? "—"}</td>
                      <td className={td}>{formatBytes(c.size_bytes)}</td>
                    </tr>
                  ))}
                </tbody>
              </Table>
            )}
          </Card>
          <Card title="Configuration">
            <JsonView value={j.config} />
          </Card>
        </div>
      </div>

      <ConfirmDialog
        open={!!confirmCancel}
        danger
        title={confirmCancel === "force" ? "Force stop job" : "Cancel job"}
        message={
          confirmCancel === "force"
            ? "Terminate the worker process immediately. Use this only if the job does not respond to a normal cancellation."
            : "Stop this job at the next batch? Checkpoints saved so far are kept."
        }
        confirmLabel={confirmCancel === "force" ? "Force stop" : "Cancel job"}
        loading={cancel.isPending}
        onConfirm={() => cancel.mutate(confirmCancel === "force")}
        onClose={() => setConfirmCancel(null)}
      />
      <ConfirmDialog open={confirmDelete} danger title="Delete job" message="Delete this job record, its logs and run artifacts? Registered models are kept." confirmLabel="Delete" loading={remove.isPending} onConfirm={() => remove.mutate()} onClose={() => setConfirmDelete(false)} />
    </div>
  );
}

function WorkerGpu({ worker, active }: { worker: string; active: boolean }) {
  const gpu = useQuery({ queryKey: qk.gpu, queryFn: api.monitoring.gpu, refetchInterval: active ? 3000 : false });
  const gpus = gpu.data?.gpus.filter((g) => g.worker === worker || worker.endsWith(g.worker) || g.worker.endsWith(worker)) ?? [];
  return (
    <Card title={`Worker GPU · ${worker}`}>
      {gpus.length === 0 ? (
        <div className="text-sm text-slate-500">No GPU reported for this worker.</div>
      ) : (
        <div className="space-y-2 text-sm">
          {gpus.map((g) => (
            <div key={g.index}>
              <div className="font-medium">
                #{g.index} {g.name}
              </div>
              <div className="text-xs text-slate-600">Utilization {g.utilization_percent ?? "—"}%</div>
              <ProgressBar value={g.utilization_percent ?? 0} />
              <div className="mt-1 text-xs text-slate-600">
                VRAM {g.memory_used_mb} / {g.memory_total_mb} MB
              </div>
              <ProgressBar value={g.memory_total_mb ? (100 * g.memory_used_mb) / g.memory_total_mb : 0} color="bg-amber-500" />
            </div>
          ))}
        </div>
      )}
    </Card>
  );
}

function LogViewer({ jobId, active, liveLines, onPolled }: { jobId: string; active: boolean; liveLines: string[]; onPolled: () => void }) {
  const [lines, setLines] = useState<string[]>([]);
  const offset = useRef(0);
  const [follow, setFollow] = useState(true);
  const boxRef = useRef<HTMLPreElement>(null);
  const [error, setError] = useState<unknown>(null);

  useEffect(() => {
    let stop = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    offset.current = 0;
    setLines([]);
    const poll = async () => {
      try {
        const r = await api.training.logs(jobId, offset.current);
        if (stop) return;
        if (r.lines.length) setLines((l) => [...l, ...r.lines].slice(-5000));
        offset.current = r.next_offset;
        onPolled();
        setError(null);
      } catch (e) {
        if (!stop) setError(e);
      }
      if (!stop && active) timer = setTimeout(poll, 3000);
    };
    poll();
    return () => {
      stop = true;
      if (timer) clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [jobId, active]);

  useEffect(() => {
    if (follow && boxRef.current) boxRef.current.scrollTop = boxRef.current.scrollHeight;
  }, [lines, liveLines, follow]);

  const all = [...lines, ...liveLines];
  return (
    <Card
      title="Logs"
      actions={
        <label className="flex items-center gap-1 text-xs text-slate-600">
          <input type="checkbox" checked={follow} onChange={(e) => setFollow(e.target.checked)} /> follow
        </label>
      }
    >
      {error ? <ErrorState error={error} /> : null}
      <pre ref={boxRef} className="h-96 overflow-auto whitespace-pre-wrap rounded bg-slate-950 p-3 font-mono text-[11px] leading-relaxed text-slate-200" data-testid="job-logs">
        {all.length ? all.join("\n") : "No log output yet."}
      </pre>
    </Card>
  );
}

export type { Job };
