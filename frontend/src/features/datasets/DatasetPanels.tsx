import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Download, GitCommit } from "lucide-react";
import { useState, type ReactNode } from "react";
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Button, Card, EmptyState, ErrorState, Field, Input, Select, Spinner, Table, Toggle, td, th } from "@/components/ui";
import { api } from "@/services/api";
import { formatDate } from "@/services/format";
import { qk } from "@/services/queryKeys";
import { toast } from "@/stores/toast";
import type { DatasetStats, ExportDatasetFormat, LabelClass, TaskType } from "@/types/api";

// ---------------------------------------------------------------- Stats
export function StatsPanel({ datasetId, taskType, classes }: { datasetId: string; taskType: TaskType; classes: LabelClass[] }) {
  const stats = useQuery({ queryKey: qk.stats(datasetId), queryFn: () => api.datasets.stats(datasetId) });
  if (stats.isLoading) return <Spinner />;
  if (stats.isError) return <ErrorState error={stats.error} />;
  return <StatsView stats={stats.data!} taskType={taskType} classes={classes} />;
}

export function StatsView({ stats, taskType, classes }: { stats: DatasetStats; taskType: TaskType; classes: LabelClass[] }) {
  const color = (name: string) => classes.find((c) => c.name === name || c.id === name)?.color ?? "#6366f1";
  const classData = Object.entries(stats.per_class).map(([name, count]) => ({ name: classes.find((c) => c.id === name)?.name ?? name, count, fill: color(name) }));
  const splitData = Object.entries(stats.per_split).map(([name, count]) => ({ name, count }));
  const anomalyData = Object.entries(stats.per_anomaly_label).map(([name, count]) => ({ name, count }));
  const defectData = Object.entries(stats.per_defect_category).map(([name, count]) => ({ name: classes.find((c) => c.id === name)?.name ?? name, count }));
  const sz = stats.image_size;

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
        <Mini label="Images" value={stats.total} />
        <Mini label="Annotated" value={stats.annotated} />
        <Mini label="Unannotated" value={stats.unannotated} />
        <Mini label="With masks" value={stats.with_masks} />
        <Mini label="Image size" value={sz.min_width ? `${sz.min_width}–${sz.max_width} × ${sz.min_height}–${sz.max_height}` : "—"} />
      </div>
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {taskType !== "anomaly" && <ChartCard title="Images per class" data={classData} colored />}
        {taskType === "anomaly" && <ChartCard title="Normal vs anomalous" data={anomalyData} />}
        {taskType === "anomaly" && defectData.length > 0 && <ChartCard title="Defect categories" data={defectData} />}
        <ChartCard title="Images per split" data={splitData} />
      </div>
    </div>
  );
}

function Mini({ label, value }: { label: string; value: ReactNode }) {
  return (
    <div className="rounded-md border border-slate-200 bg-white p-3">
      <div className="text-xs text-slate-500">{label}</div>
      <div className="text-lg font-semibold text-slate-900">{value}</div>
    </div>
  );
}

function ChartCard({ title, data, colored }: { title: string; data: { name: string; count: number; fill?: string }[]; colored?: boolean }) {
  return (
    <Card title={title}>
      {data.length === 0 ? (
        <div className="text-sm text-slate-500">No data</div>
      ) : (
        <div className="h-56">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={data}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="name" tick={{ fontSize: 11 }} interval={0} />
              <YAxis allowDecimals={false} tick={{ fontSize: 11 }} width={36} />
              <Tooltip />
              <Bar dataKey="count" fill="#6366f1" isAnimationActive={false}>
                {data.map((d) => (
                  <Cell key={d.name} fill={colored && d.fill ? d.fill : "#6366f1"} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}
    </Card>
  );
}

// ---------------------------------------------------------------- Splits
export function SplitPanel({ datasetId, taskType }: { datasetId: string; taskType: TaskType }) {
  const qc = useQueryClient();
  const [train, setTrain] = useState(0.7);
  const [val, setVal] = useState(0.2);
  const [test, setTest] = useState(0.1);
  const [seed, setSeed] = useState(42);
  const [stratify, setStratify] = useState(true);
  const [onlyUnassigned, setOnlyUnassigned] = useState(false);
  const sum = +(train + val + test).toFixed(4);
  const run = useMutation({
    mutationFn: () => api.datasets.autoSplit(datasetId, { train, val, test, seed, stratify, only_unassigned: onlyUnassigned }),
    onSuccess: (s) => {
      toast.success(`Split applied: train ${s.per_split.train}, val ${s.per_split.val}, test ${s.per_split.test}`);
      qc.invalidateQueries({ queryKey: ["dataset", datasetId] });
    },
  });
  return (
    <Card title="Train / validation / test split">
      {taskType === "anomaly" && <p className="mb-3 text-xs text-slate-500">Anomalous images are never placed in the training split (Anomalib convention: train on normal images only).</p>}
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <Field label="Train">
          <Input type="number" step="0.05" min={0} max={1} value={train} onChange={(e) => setTrain(Number(e.target.value))} aria-label="Train ratio" />
        </Field>
        <Field label="Validation">
          <Input type="number" step="0.05" min={0} max={1} value={val} onChange={(e) => setVal(Number(e.target.value))} aria-label="Validation ratio" />
        </Field>
        <Field label="Test">
          <Input type="number" step="0.05" min={0} max={1} value={test} onChange={(e) => setTest(Number(e.target.value))} aria-label="Test ratio" />
        </Field>
        <Field label="Seed">
          <Input type="number" value={seed} onChange={(e) => setSeed(Number(e.target.value))} />
        </Field>
      </div>
      <div className="mt-3 flex flex-wrap items-center gap-4">
        <Toggle checked={stratify} onChange={setStratify} label="Stratify by class" />
        <Toggle checked={onlyUnassigned} onChange={setOnlyUnassigned} label="Only unassigned images" />
      </div>
      {Math.abs(sum - 1) > 0.001 && <p className="mt-2 text-xs text-rose-600">Ratios must sum to 1 (currently {sum}).</p>}
      <div className="mt-3">
        <Button variant="primary" disabled={Math.abs(sum - 1) > 0.001} loading={run.isPending} onClick={() => run.mutate()}>
          Apply split
        </Button>
      </div>
    </Card>
  );
}

// ---------------------------------------------------------------- Versions
export function CreateVersionButton({ datasetId, onCreated, size }: { datasetId: string; onCreated?: (id: string) => void; size?: "sm" | "md" }) {
  const qc = useQueryClient();
  const [note, setNote] = useState("");
  const create = useMutation({
    mutationFn: () => api.datasets.createVersion(datasetId, note),
    onSuccess: (v) => {
      toast.success(`Created dataset version v${v.version} (${v.item_count} images)`);
      setNote("");
      qc.invalidateQueries({ queryKey: qk.versions(datasetId) });
      qc.invalidateQueries({ queryKey: qk.dataset(datasetId) });
      onCreated?.(v.id);
    },
  });
  return (
    <div className="flex gap-2">
      <Input value={note} onChange={(e) => setNote(e.target.value)} placeholder="Version note (optional)" aria-label="Version note" />
      <Button variant="primary" size={size} loading={create.isPending} onClick={() => create.mutate()}>
        <GitCommit className="h-4 w-4" /> Snapshot
      </Button>
    </div>
  );
}

export function VersionsPanel({ datasetId }: { datasetId: string }) {
  const versions = useQuery({ queryKey: qk.versions(datasetId), queryFn: () => api.datasets.versions(datasetId) });
  return (
    <Card title="Dataset versions" actions={<span className="text-xs text-slate-500">Immutable snapshots used for training</span>}>
      <div className="mb-3 max-w-xl">
        <CreateVersionButton datasetId={datasetId} />
      </div>
      {versions.isLoading && <Spinner />}
      {versions.isError && <ErrorState error={versions.error} />}
      {versions.data?.length === 0 && <EmptyState title="No versions" description="Snapshot the dataset to freeze its annotations and splits for training." />}
      {versions.data && versions.data.length > 0 && (
        <Table>
          <thead>
            <tr>
              <th className={th}>Version</th>
              <th className={th}>Note</th>
              <th className={th}>Images</th>
              <th className={th}>Annotated</th>
              <th className={th}>Train / Val / Test</th>
              <th className={th}>Created</th>
              <th className={th} />
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {versions.data.map((v) => (
              <tr key={v.id}>
                <td className={`${td} font-medium`}>v{v.version}</td>
                <td className={td}>{v.note || "—"}</td>
                <td className={td}>{v.item_count}</td>
                <td className={td}>{v.stats?.annotated ?? "—"}</td>
                <td className={td}>{v.stats ? `${v.stats.per_split.train} / ${v.stats.per_split.val} / ${v.stats.per_split.test}` : "—"}</td>
                <td className={`${td} text-xs`}>{formatDate(v.created_at)}</td>
                <td className={td}>
                  <a className="text-xs text-indigo-600" href={api.datasets.exportUrl(datasetId, "manifest", v.id)}>
                    manifest
                  </a>
                </td>
              </tr>
            ))}
          </tbody>
        </Table>
      )}
    </Card>
  );
}

// ---------------------------------------------------------------- Export
const EXPORT_FORMATS: Record<TaskType, { value: ExportDatasetFormat; label: string }[]> = {
  classification: [
    { value: "imagefolder", label: "ImageFolder (class sub-folders)" },
    { value: "manifest", label: "Manifest JSON + images" },
  ],
  anomaly: [
    { value: "anomalib_folder", label: "Anomalib folder layout" },
    { value: "manifest", label: "Manifest JSON + images" },
  ],
  segmentation: [
    { value: "segmentation_pairs", label: "Image/mask pairs" },
    { value: "manifest", label: "Manifest JSON + images" },
  ],
};

export function ExportPanel({ datasetId, taskType }: { datasetId: string; taskType: TaskType }) {
  const versions = useQuery({ queryKey: qk.versions(datasetId), queryFn: () => api.datasets.versions(datasetId) });
  const [format, setFormat] = useState<ExportDatasetFormat>(EXPORT_FORMATS[taskType][0].value);
  const [versionId, setVersionId] = useState("");
  return (
    <Card title="Export dataset">
      <div className="grid max-w-2xl grid-cols-1 gap-3 md:grid-cols-2">
        <Field label="Format">
          <Select value={format} onChange={(e) => setFormat(e.target.value as ExportDatasetFormat)}>
            {EXPORT_FORMATS[taskType].map((f) => (
              <option key={f.value} value={f.value}>
                {f.label}
              </option>
            ))}
          </Select>
        </Field>
        <Field label="Version">
          <Select value={versionId} onChange={(e) => setVersionId(e.target.value)}>
            <option value="">Current (live annotations)</option>
            {versions.data?.map((v) => (
              <option key={v.id} value={v.id}>
                v{v.version} {v.note && `— ${v.note}`}
              </option>
            ))}
          </Select>
        </Field>
      </div>
      <a href={api.datasets.exportUrl(datasetId, format, versionId || undefined)} className="mt-3 inline-block">
        <Button variant="primary">
          <Download className="h-4 w-4" /> Download ZIP
        </Button>
      </a>
    </Card>
  );
}
