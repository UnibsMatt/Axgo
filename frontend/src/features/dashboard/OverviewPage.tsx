import { useQuery } from "@tanstack/react-query";
import { Boxes, Database, FolderKanban, HardDrive, Image as ImageIcon, PlayCircle } from "lucide-react";
import { Link } from "react-router-dom";
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Card, ErrorState, Notice, PageHeader, ProgressBar, Spinner, StatCard, StatusBadge, Table, td, th } from "@/components/ui";
import { api } from "@/services/api";
import { formatBytes, formatDate } from "@/services/format";
import { qk } from "@/services/queryKeys";
import { useSystemHistory } from "@/features/monitoring/useSystemHistory";

const PALETTE = ["#6366f1", "#10b981", "#f59e0b", "#ef4444", "#06b6d4", "#a855f7"];

export function OverviewPage() {
  const overview = useQuery({ queryKey: qk.overview, queryFn: api.monitoring.overview, refetchInterval: 10_000 });
  const hardware = useQuery({ queryKey: qk.hardware, queryFn: api.hardware, refetchInterval: 30_000 });
  const recentJobs = useQuery({ queryKey: qk.jobs({ limit: 8 }), queryFn: () => api.training.list({ limit: 8 }), refetchInterval: 10_000 });
  const { system, gpu, history } = useSystemHistory();
  const o = overview.data;
  const gpuKeys = Object.keys(history[history.length - 1] ?? {}).filter((k) => k.startsWith("gpu"));

  return (
    <div>
      <PageHeader title="Overview" subtitle="Platform activity and resource utilization" />

      {hardware.data && (
        <div className="mb-4">
          {hardware.data.summary.gpu_available ? (
            <Notice tone="info">{hardware.data.summary.message}</Notice>
          ) : (
            <Notice tone="warning">
              No GPU detected on any worker — training will run on CPU (slower; prefer small architectures). {hardware.data.summary.message}{" "}
              <Link className="underline" to="/hardware">
                Hardware details
              </Link>
            </Notice>
          )}
        </div>
      )}

      {overview.isError ? (
        <ErrorState error={overview.error} onRetry={() => overview.refetch()} />
      ) : !o ? (
        <Spinner />
      ) : (
        <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-6">
          <StatCard label="Projects" value={o.projects} icon={<FolderKanban className="h-4 w-4" />} />
          <StatCard label="Datasets" value={o.datasets} hint={`${o.images} images`} icon={<Database className="h-4 w-4" />} />
          <StatCard label="Training jobs" value={o.jobs.total} hint={`${o.jobs.queued + o.jobs.pending} waiting`} icon={<PlayCircle className="h-4 w-4" />} />
          <StatCard label="Running" value={o.jobs.running} hint={`${o.jobs.completed} completed`} icon={<PlayCircle className="h-4 w-4 text-sky-500" />} />
          <StatCard label="Failed / cancelled" value={`${o.jobs.failed} / ${o.jobs.cancelled}`} icon={<PlayCircle className="h-4 w-4 text-rose-500" />} />
          <StatCard label="Trained models" value={o.models} hint={`${o.exports} exports`} icon={<Boxes className="h-4 w-4" />} />
        </div>
      )}

      <div className="mt-4 grid grid-cols-1 gap-4 xl:grid-cols-3">
        <Card title="CPU / RAM / Disk (%)" className="xl:col-span-2">
          {history.length === 0 ? (
            system.isError ? <ErrorState error={system.error} /> : <Spinner />
          ) : (
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={history}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="t" tick={{ fontSize: 11 }} minTickGap={40} />
                  <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} width={32} />
                  <Tooltip />
                  <Legend />
                  <Line type="monotone" dataKey="cpu" name="CPU" stroke={PALETTE[0]} dot={false} isAnimationActive={false} />
                  <Line type="monotone" dataKey="ram" name="RAM" stroke={PALETTE[1]} dot={false} isAnimationActive={false} />
                  <Line type="monotone" dataKey="disk" name="Disk" stroke={PALETTE[2]} dot={false} isAnimationActive={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}
        </Card>
        <Card title="Resources">
          {system.data ? (
            <div className="space-y-3 text-sm">
              <ResourceRow label="CPU" pct={system.data.cpu_percent} />
              <ResourceRow label="RAM" pct={system.data.memory.percent} detail={`${formatBytes(system.data.memory.used_bytes)} / ${formatBytes(system.data.memory.total_bytes)}`} />
              <ResourceRow label="Disk" pct={system.data.disk.percent} detail={`${formatBytes(system.data.disk.free_bytes)} free`} />
              <div className="flex items-center justify-between text-slate-600">
                <span className="flex items-center gap-1">
                  <HardDrive className="h-4 w-4" /> Artifact storage
                </span>
                <span>{formatBytes(system.data.storage.used_bytes)}</span>
              </div>
              <div className="flex items-center justify-between text-slate-600">
                <span>Queue ({system.data.queue.backend})</span>
                <span>
                  {system.data.queue.length} queued · {system.data.queue.active} active · {system.data.workers_online} workers
                </span>
              </div>
            </div>
          ) : (
            <Spinner />
          )}
        </Card>
      </div>

      <div className="mt-4 grid grid-cols-1 gap-4 xl:grid-cols-3">
        <Card title="GPU utilization & VRAM (%)" className="xl:col-span-2">
          {gpu.data && gpu.data.gpus.length === 0 ? (
            <div className="text-sm text-slate-500">No GPUs reported. Training runs on CPU.</div>
          ) : gpuKeys.length === 0 ? (
            <Spinner />
          ) : (
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={history}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="t" tick={{ fontSize: 11 }} minTickGap={40} />
                  <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} width={32} />
                  <Tooltip />
                  <Legend />
                  {gpuKeys.map((k, i) => (
                    <Line key={k} type="monotone" dataKey={k} name={k.replace("_util", " util").replace("_vram", " VRAM")} stroke={PALETTE[i % PALETTE.length]} strokeDasharray={k.endsWith("_vram") ? "4 2" : undefined} dot={false} isAnimationActive={false} />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}
        </Card>
        <Card title="GPUs">
          {(gpu.data?.gpus ?? []).length === 0 ? (
            <div className="text-sm text-slate-500">—</div>
          ) : (
            <div className="space-y-3 text-sm">
              {gpu.data!.gpus.map((g) => (
                <div key={`${g.worker}-${g.index}`}>
                  <div className="flex justify-between font-medium">
                    <span>
                      #{g.index} {g.name}
                    </span>
                    <span className="text-xs text-slate-500">{g.worker}</span>
                  </div>
                  <ResourceRow label="Util" pct={g.utilization_percent ?? 0} />
                  <ResourceRow label="VRAM" pct={g.memory_total_mb ? (100 * g.memory_used_mb) / g.memory_total_mb : 0} detail={`${g.memory_used_mb} / ${g.memory_total_mb} MB`} />
                </div>
              ))}
            </div>
          )}
        </Card>
      </div>

      <Card title="Recent jobs" className="mt-4" actions={<Link to="/jobs" className="text-sm text-indigo-600">All jobs →</Link>}>
        {recentJobs.data && recentJobs.data.length === 0 ? (
          <div className="text-sm text-slate-500">
            No jobs yet. <Link className="text-indigo-600" to="/training/new">Train a model</Link>.
          </div>
        ) : (
          <Table>
            <thead>
              <tr>
                <th className={th}>Job</th>
                <th className={th}>Kind</th>
                <th className={th}>Model</th>
                <th className={th}>Status</th>
                <th className={th}>Progress</th>
                <th className={th}>Created</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {(recentJobs.data ?? []).map((j) => (
                <tr key={j.id}>
                  <td className={td}>
                    <Link className="text-indigo-600" to={`/jobs/${j.id}`}>
                      {j.name || j.id.slice(0, 8)}
                    </Link>
                  </td>
                  <td className={td}>{j.kind}</td>
                  <td className={td}>
                    {j.family}/{j.architecture}
                  </td>
                  <td className={td}>
                    <StatusBadge status={j.status} />
                  </td>
                  <td className={`${td} w-40`}>
                    <ProgressBar value={j.progress?.percent ?? (j.status === "completed" ? 100 : 0)} />
                  </td>
                  <td className={td}>{formatDate(j.created_at)}</td>
                </tr>
              ))}
            </tbody>
          </Table>
        )}
      </Card>
      <div className="mt-2 flex items-center gap-1 text-xs text-slate-400">
        <ImageIcon className="h-3 w-3" /> Resource charts refresh every 3 s.
      </div>
    </div>
  );
}

function ResourceRow({ label, pct, detail }: { label: string; pct: number; detail?: string }) {
  const color = pct > 90 ? "bg-rose-500" : pct > 70 ? "bg-amber-500" : "bg-indigo-600";
  return (
    <div>
      <div className="mb-0.5 flex justify-between text-xs text-slate-600">
        <span>{label}</span>
        <span>
          {pct.toFixed(0)}%{detail ? ` · ${detail}` : ""}
        </span>
      </div>
      <ProgressBar value={pct} color={color} />
    </div>
  );
}
