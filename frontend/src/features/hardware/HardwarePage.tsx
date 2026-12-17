import { useQuery } from "@tanstack/react-query";
import { Cpu } from "lucide-react";
import { Badge, Card, EmptyState, ErrorState, Notice, PageHeader, Spinner, StatusBadge, Table, td, th } from "@/components/ui";
import { api } from "@/services/api";
import { formatBytes, formatDate } from "@/services/format";
import { qk } from "@/services/queryKeys";
import type { HardwareInfo, WorkerInfo } from "@/types/api";

export function HardwarePage() {
  const hw = useQuery({ queryKey: qk.hardware, queryFn: api.hardware, refetchInterval: 10_000 });
  if (hw.isLoading) return <Spinner />;
  if (hw.isError) return <ErrorState error={hw.error} onRetry={() => hw.refetch()} />;
  const h = hw.data!;
  return (
    <div>
      <PageHeader title="Hardware" subtitle="API process and training workers. Only workers receive GPU access." />
      <div className="mb-4">
        <Notice tone={h.summary.gpu_available ? "info" : "warning"}>
          <Cpu className="mr-1 inline h-4 w-4" />
          {h.summary.message} · device options: {h.summary.device_options.join(", ")}
        </Notice>
      </div>
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <Card title="API process">
          <HardwareDetails info={h.api} />
        </Card>
        {h.workers.length === 0 && (
          <Card title="Workers">
            <EmptyState
              title="No workers online"
              description="Start a worker (docker compose up worker) — jobs stay queued until one is available. In inline mode jobs run inside the API process."
            />
          </Card>
        )}
        {h.workers.map((w) => (
          <WorkerCard key={w.name} worker={w} />
        ))}
      </div>
    </div>
  );
}

function WorkerCard({ worker }: { worker: WorkerInfo }) {
  const plugins = Object.entries(worker.plugins ?? {});
  return (
    <Card
      title={
        <span className="flex items-center gap-2">
          Worker {worker.name} <StatusBadge status={worker.status} />
        </span>
      }
      actions={<span className="text-xs text-slate-500">last seen {formatDate(worker.last_seen)}</span>}
    >
      <div className="mb-2 text-sm text-slate-600">
        concurrency {worker.concurrency} · active jobs {worker.active_jobs.length}
      </div>
      <HardwareDetails info={worker.hardware} />
      {plugins.length > 0 && (
        <div className="mt-4">
          <div className="mb-1 text-sm font-medium">Model plugins</div>
          <Table>
            <thead>
              <tr>
                <th className={th}>Model</th>
                <th className={th}>Available</th>
                <th className={th}>Reason</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {plugins.map(([key, a]) => (
                <tr key={key}>
                  <td className={td}>{key}</td>
                  <td className={td}>
                    <Badge color={a.available ? "green" : "red"}>{a.available ? "yes" : "no"}</Badge>
                  </td>
                  <td className={`${td} text-xs`}>{a.reason ?? ""}</td>
                </tr>
              ))}
            </tbody>
          </Table>
        </div>
      )}
    </Card>
  );
}

export function HardwareDetails({ info }: { info: HardwareInfo }) {
  return (
    <div className="space-y-3 text-sm">
      <dl className="grid grid-cols-2 gap-x-3 gap-y-1.5">
        <Row label="Host" value={info.hostname} />
        <Row label="OS" value={info.os} />
        <Row label="Python" value={info.python_version} />
        <Row label="CPU" value={`${info.cpu.model ?? "?"} (${info.cpu.physical_cores ?? "?"}c / ${info.cpu.logical_cores ?? "?"}t)`} />
        <Row label="RAM" value={formatBytes(info.memory.total_bytes)} />
        <Row label="PyTorch" value={info.torch.installed ? info.torch.version ?? "installed" : "not installed"} />
        <Row label="CUDA" value={info.torch.cuda_available ? `available (CUDA ${info.torch.cuda_version ?? "?"}, cuDNN ${info.torch.cudnn_version ?? "?"})` : "not available"} />
        <Row label="ONNX Runtime" value={info.onnxruntime.installed ? `${info.onnxruntime.version ?? ""} · ${(info.onnxruntime.providers ?? []).join(", ")}` : "not installed"} />
      </dl>
      {info.gpus.length > 0 ? (
        <Table>
          <thead>
            <tr>
              <th className={th}>#</th>
              <th className={th}>GPU</th>
              <th className={th}>Memory</th>
              <th className={th}>Util</th>
              <th className={th}>CC</th>
              <th className={th}>Temp</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {info.gpus.map((g) => (
              <tr key={g.index}>
                <td className={td}>{g.index}</td>
                <td className={td}>{g.name}</td>
                <td className={td}>
                  {g.memory_used_mb} / {g.memory_total_mb} MB
                </td>
                <td className={td}>{g.utilization_percent ?? "—"}%</td>
                <td className={td}>{g.compute_capability ?? "—"}</td>
                <td className={td}>{g.temperature_c ?? "—"}°C</td>
              </tr>
            ))}
          </tbody>
        </Table>
      ) : (
        <div className="text-slate-500">No GPU visible to this process.</div>
      )}
    </div>
  );
}

function Row({ label, value }: { label: string; value: string }) {
  return (
    <>
      <dt className="text-slate-500">{label}</dt>
      <dd className="break-words text-slate-900">{value}</dd>
    </>
  );
}
