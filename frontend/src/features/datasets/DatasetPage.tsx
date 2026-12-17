import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { PenTool, Trash2 } from "lucide-react";
import { useMemo, useState, type ReactNode } from "react";
import { Link, useParams } from "react-router-dom";
import { Badge, Button, Card, ConfirmDialog, EmptyState, ErrorState, Input, Modal, PageHeader, Select, Spinner, Tabs } from "@/components/ui";
import { useSelection } from "@/hooks/useSelection";
import { api, apiUrl } from "@/services/api";
import { formatBytes, formatDate } from "@/services/format";
import { qk } from "@/services/queryKeys";
import { toast } from "@/stores/toast";
import type { DatasetItem, ImageQuery, LabelClass, Project, Split } from "@/types/api";
import { ImageGrid } from "./ImageGrid";
import { Pagination } from "./Pagination";
import { ExportPanel, SplitPanel, StatsPanel, VersionsPanel } from "./DatasetPanels";
import { UploadPanel } from "./UploadPanel";

type Tab = "gallery" | "upload" | "stats" | "splits" | "versions" | "export";
const PAGE = 60;

export function DatasetPage() {
  const { datasetId = "" } = useParams();
  const dataset = useQuery({ queryKey: qk.dataset(datasetId), queryFn: () => api.datasets.get(datasetId) });
  const projectId = dataset.data?.project_id ?? "";
  const project = useQuery({ queryKey: qk.project(projectId), queryFn: () => api.projects.get(projectId), enabled: !!projectId });
  const classes = useQuery({ queryKey: qk.classes(projectId), queryFn: () => api.projects.classes(projectId), enabled: !!projectId });
  const [tab, setTab] = useState<Tab>("gallery");

  if (dataset.isLoading || (projectId && project.isLoading)) return <Spinner />;
  if (dataset.isError) return <ErrorState error={dataset.error} onRetry={() => dataset.refetch()} />;
  if (project.isError) return <ErrorState error={project.error} />;
  const d = dataset.data!;
  const p = project.data!;

  return (
    <div>
      <PageHeader
        title={d.name}
        subtitle={
          <span>
            <Link className="text-indigo-600" to={`/projects/${p.id}`}>
              {p.name}
            </Link>{" "}
            · {p.task_type} · {d.item_count} images · created {formatDate(d.created_at)}
          </span>
        }
        actions={
          <Link to={`/datasets/${d.id}/annotate`}>
            <Button variant="primary">
              <PenTool className="h-4 w-4" /> Annotate
            </Button>
          </Link>
        }
      />
      <Tabs<Tab>
        value={tab}
        onChange={setTab}
        tabs={[
          { id: "gallery", label: "Gallery" },
          { id: "upload", label: "Upload / import" },
          { id: "stats", label: "Statistics" },
          { id: "splits", label: "Splits" },
          { id: "versions", label: "Versions" },
          { id: "export", label: "Export" },
        ]}
      />
      {tab === "gallery" && <GalleryTab datasetId={d.id} project={p} classes={classes.data ?? []} />}
      {tab === "upload" && <UploadPanel datasetId={d.id} projectId={p.id} taskType={p.task_type} />}
      {tab === "stats" && <StatsPanel datasetId={d.id} taskType={p.task_type} classes={classes.data ?? []} />}
      {tab === "splits" && <SplitPanel datasetId={d.id} taskType={p.task_type} />}
      {tab === "versions" && <VersionsPanel datasetId={d.id} />}
      {tab === "export" && <ExportPanel datasetId={d.id} taskType={p.task_type} />}
    </div>
  );
}

export function AnnotationBadges({ item, classes, taskType }: { item: DatasetItem; classes: LabelClass[]; taskType: Project["task_type"] }) {
  const a = item.annotation;
  const badges: ReactNode[] = [];
  if (taskType === "classification") {
    for (const id of a?.labels ?? []) {
      const c = classes.find((x) => x.id === id);
      badges.push(
        <span key={id} className="rounded px-1 text-[10px] font-medium text-white shadow" style={{ backgroundColor: c?.color ?? "#64748b" }}>
          {c?.name ?? "?"}
        </span>,
      );
    }
  } else if (taskType === "anomaly") {
    const status = anomalyStatus(item);
    if (status !== "unannotated")
      badges.push(
        <Badge key="s" color={status === "normal" ? "green" : status === "anomalous" ? "red" : "amber"}>
          {status}
        </Badge>,
      );
    if (a?.has_mask) badges.push(<Badge key="m" color="violet">mask</Badge>);
  } else if (a?.has_mask) {
    badges.push(<Badge key="m" color="violet">mask</Badge>);
  }
  if (item.split !== "unassigned") badges.push(<Badge key="split">{item.split}</Badge>);
  return <>{badges}</>;
}

export function anomalyStatus(item: DatasetItem): "unannotated" | "normal" | "anomalous" | "partial" {
  const a = item.annotation;
  if (!a || a.status === "unannotated") return "unannotated";
  if (a.status === "partial") return "partial";
  return a.anomaly_label ?? "unannotated";
}

function GalleryTab({ datasetId, project, classes }: { datasetId: string; project: Project; classes: LabelClass[] }) {
  const qc = useQueryClient();
  const [query, setQuery] = useState<ImageQuery>({ offset: 0, limit: PAGE });
  const images = useQuery({ queryKey: qk.images(datasetId, query), queryFn: () => api.datasets.images(datasetId, query), placeholderData: keepPreviousData });
  const ids = useMemo(() => images.data?.items.map((i) => i.id) ?? [], [images.data]);
  const sel = useSelection(ids);
  const [preview, setPreview] = useState<DatasetItem | null>(null);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [targetSplit, setTargetSplit] = useState<Split>("train");

  const setFilter = (patch: Partial<ImageQuery>) => {
    sel.clear();
    setQuery((q) => ({ ...q, ...patch, offset: 0 }));
  };
  const invalidate = () => qc.invalidateQueries({ queryKey: ["dataset", datasetId] });

  const setSplit = useMutation({
    mutationFn: () => api.datasets.setSplit(datasetId, [...sel.selected], targetSplit),
    onSuccess: (r) => {
      toast.success(`${r.updated} image(s) moved to ${targetSplit}`);
      invalidate();
    },
  });
  const del = useMutation({
    mutationFn: () => api.datasets.deleteImages(datasetId, [...sel.selected]),
    onSuccess: (r) => {
      toast.success(`${r.deleted} image(s) deleted`);
      sel.clear();
      setConfirmDelete(false);
      invalidate();
      qc.invalidateQueries({ queryKey: qk.dataset(datasetId) });
    },
  });

  return (
    <Card>
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <Input placeholder="Search file name…" className="w-48" value={query.search ?? ""} onChange={(e) => setFilter({ search: e.target.value })} />
        <Select className="w-36" value={query.split ?? ""} onChange={(e) => setFilter({ split: e.target.value as Split })} aria-label="Filter split">
          <option value="">All splits</option>
          <option value="train">train</option>
          <option value="val">val</option>
          <option value="test">test</option>
          <option value="unassigned">unassigned</option>
        </Select>
        <Select className="w-40" value={query.status ?? ""} onChange={(e) => setFilter({ status: e.target.value as ImageQuery["status"] })} aria-label="Filter status">
          <option value="">All statuses</option>
          <option value="annotated">annotated</option>
          <option value="unannotated">unannotated</option>
          <option value="partial">partial</option>
        </Select>
        {project.task_type === "anomaly" ? (
          <Select className="w-40" value={query.anomaly_label ?? ""} onChange={(e) => setFilter({ anomaly_label: e.target.value as ImageQuery["anomaly_label"] })} aria-label="Filter anomaly label">
            <option value="">Normal + anomalous</option>
            <option value="normal">normal</option>
            <option value="anomalous">anomalous</option>
            <option value="none">no label</option>
          </Select>
        ) : (
          <Select className="w-40" value={query.class_id ?? ""} onChange={(e) => setFilter({ class_id: e.target.value })} aria-label="Filter class">
            <option value="">All classes</option>
            {classes.map((c) => (
              <option key={c.id} value={c.id}>
                {c.name}
              </option>
            ))}
          </Select>
        )}
        <div className="ml-auto flex items-center gap-2 text-sm">
          {sel.selected.size > 0 ? (
            <>
              <span className="text-slate-600">{sel.selected.size} selected</span>
              <Select className="w-28" value={targetSplit} onChange={(e) => setTargetSplit(e.target.value as Split)} aria-label="Target split">
                <option value="train">train</option>
                <option value="val">val</option>
                <option value="test">test</option>
                <option value="unassigned">unassigned</option>
              </Select>
              <Button size="sm" loading={setSplit.isPending} onClick={() => setSplit.mutate()}>
                Set split
              </Button>
              <Button size="sm" variant="danger" onClick={() => setConfirmDelete(true)}>
                <Trash2 className="h-3.5 w-3.5" /> Delete
              </Button>
              <Button size="sm" variant="ghost" onClick={sel.clear}>
                Clear
              </Button>
            </>
          ) : (
            <Button size="sm" variant="ghost" onClick={sel.selectAll} disabled={ids.length === 0}>
              Select page
            </Button>
          )}
        </div>
      </div>

      {images.isLoading && <Spinner />}
      {images.isError && <ErrorState error={images.error} />}
      {images.data && images.data.items.length === 0 && <EmptyState title="No images" description="Upload images in the “Upload / import” tab, or change the filters." />}
      {images.data && images.data.items.length > 0 && (
        <>
          <ImageGrid
            items={images.data.items}
            selected={sel.selected}
            onItemClick={(item, e) => sel.click(item.id, e)}
            onItemDoubleClick={setPreview}
            renderBadges={(item) => <AnnotationBadges item={item} classes={classes} taskType={project.task_type} />}
          />
          <div className="mt-3">
            <Pagination offset={query.offset ?? 0} limit={PAGE} total={images.data.total} onChange={(offset) => setQuery((q) => ({ ...q, offset }))} />
          </div>
          <p className="mt-1 text-xs text-slate-400">Click to select · Ctrl/Cmd-click to toggle · Shift-click for a range · double-click to preview</p>
        </>
      )}

      <Modal open={!!preview} onClose={() => setPreview(null)} title={preview?.original_name ?? ""} wide>
        {preview && (
          <div className="grid gap-4 md:grid-cols-[1fr_240px]">
            <div className="checkerboard flex items-center justify-center rounded">
              <img src={apiUrl(preview.image_url)} alt={preview.original_name} className="max-h-[70vh] object-contain" />
            </div>
            <dl className="space-y-1 text-sm">
              <dt className="text-xs text-slate-500">Dimensions</dt>
              <dd>
                {preview.width} × {preview.height}
              </dd>
              <dt className="text-xs text-slate-500">Size</dt>
              <dd>{formatBytes(preview.size_bytes)}</dd>
              <dt className="text-xs text-slate-500">Split</dt>
              <dd>{preview.split}</dd>
              <dt className="text-xs text-slate-500">Annotation</dt>
              <dd className="flex flex-wrap gap-1">
                <AnnotationBadges item={preview} classes={classes} taskType={project.task_type} />
                {!preview.annotation && "—"}
              </dd>
              <dt className="text-xs text-slate-500">Uploaded</dt>
              <dd>{formatDate(preview.created_at)}</dd>
            </dl>
          </div>
        )}
      </Modal>
      <ConfirmDialog
        open={confirmDelete}
        danger
        title="Delete images"
        message={`Delete ${sel.selected.size} image(s) and their annotations? Existing dataset versions are not affected.`}
        confirmLabel="Delete"
        loading={del.isPending}
        onConfirm={() => del.mutate()}
        onClose={() => setConfirmDelete(false)}
      />
    </Card>
  );
}
