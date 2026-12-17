import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { ChevronLeft, ChevronRight, Save, Trash2 } from "lucide-react";
import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Badge, Button, Card, EmptyState, ErrorState, PageHeader, ProgressBar, Select, Spinner } from "@/components/ui";
import { useHotkeys } from "@/hooks/useHotkeys";
import { api, apiUrl } from "@/services/api";
import { qk } from "@/services/queryKeys";
import { toast } from "@/stores/toast";
import type { Annotation, AnnotationUpsert, Dataset, DatasetItem, ImageQuery, Page, Project } from "@/types/api";
import { anomalyStatus } from "@/features/datasets/DatasetPage";
import { Pagination } from "@/features/datasets/Pagination";
import { MaskEditor, type MaskEditorHandle } from "./MaskEditor";

const PAGE = 100;
type UiStatus = "unannotated" | "normal" | "anomalous" | "partial";

const STATUS_META: Record<UiStatus, { key: string; color: "slate" | "green" | "red" | "amber"; label: string }> = {
  normal: { key: "N", color: "green", label: "Normal" },
  anomalous: { key: "A", color: "red", label: "Anomalous" },
  partial: { key: "P", color: "amber", label: "Partially annotated" },
  unannotated: { key: "U", color: "slate", label: "Unannotated" },
};

function statusToUpsert(itemId: string, status: UiStatus, current: Annotation | null): AnnotationUpsert {
  switch (status) {
    case "normal":
      return { item_id: itemId, anomaly_label: "normal", status: "annotated" };
    case "anomalous":
      return { item_id: itemId, anomaly_label: "anomalous", status: "annotated" };
    case "partial":
      return { item_id: itemId, anomaly_label: current?.anomaly_label ?? "anomalous", status: "partial" };
    default:
      return { item_id: itemId, anomaly_label: null, status: "unannotated" };
  }
}

export function AnomalyAnnotator({ dataset, project, back }: { dataset: Dataset; project: Project; back: ReactNode }) {
  const qc = useQueryClient();
  const classes = useQuery({ queryKey: qk.classes(project.id), queryFn: () => api.projects.classes(project.id) });
  const stats = useQuery({ queryKey: qk.stats(dataset.id), queryFn: () => api.datasets.stats(dataset.id) });
  const [query, setQuery] = useState<ImageQuery>({ offset: 0, limit: PAGE });
  const imagesKey = qk.images(dataset.id, query);
  const images = useQuery({ queryKey: imagesKey, queryFn: () => api.datasets.images(dataset.id, query), placeholderData: keepPreviousData });
  const items = useMemo(() => images.data?.items ?? [], [images.data]);
  const [currentId, setCurrentId] = useState<string | null>(null);
  const current = items.find((i) => i.id === currentId) ?? null;
  const editor = useRef<MaskEditorHandle>(null);
  const [dirty, setDirty] = useState(false);

  useEffect(() => {
    if (items.length && (!currentId || !items.some((i) => i.id === currentId))) setCurrentId(items[0].id);
  }, [items, currentId]);

  useEffect(() => {
    const onBeforeUnload = (e: BeforeUnloadEvent) => {
      if (dirty) {
        e.preventDefault();
        e.returnValue = "";
      }
    };
    window.addEventListener("beforeunload", onBeforeUnload);
    return () => window.removeEventListener("beforeunload", onBeforeUnload);
  }, [dirty]);

  const patchItem = (itemId: string, annotation: Annotation) => {
    qc.setQueryData<Page<DatasetItem>>(imagesKey, (old) => (old ? { ...old, items: old.items.map((i) => (i.id === itemId ? { ...i, annotation } : i)) } : old));
  };
  const afterChange = () => {
    qc.invalidateQueries({ queryKey: qk.stats(dataset.id) });
    qc.invalidateQueries({ queryKey: qk.dataset(dataset.id) });
  };

  const upsert = useMutation({
    mutationFn: (body: AnnotationUpsert) => api.annotations.upsert(body),
    onSuccess: (a) => {
      patchItem(a.item_id, a);
      afterChange();
    },
    onError: (e) => toast.error(e),
  });

  const saveMask = useMutation({
    mutationFn: async () => {
      if (!current || !editor.current) throw new Error("Nothing to save");
      const png = await editor.current.exportPng();
      let ann = await api.annotations.saveMask(current.id, png);
      if (ann.anomaly_label !== "anomalous" && !editor.current.isEmpty()) {
        ann = await api.annotations.upsert({ item_id: current.id, anomaly_label: "anomalous", status: ann.status === "partial" ? "partial" : "annotated" });
      }
      return ann;
    },
    onSuccess: (a) => {
      editor.current?.markSaved();
      patchItem(a.item_id, a);
      afterChange();
      toast.success("Mask saved");
    },
    onError: (e) => toast.error(e),
  });

  const deleteMask = useMutation({
    mutationFn: async () => {
      if (!current) return;
      await api.annotations.deleteMask(current.id);
    },
    onSuccess: () => {
      editor.current?.clear();
      editor.current?.markSaved();
      qc.invalidateQueries({ queryKey: imagesKey });
      afterChange();
      toast.success("Mask deleted");
    },
  });

  const setStatus = (status: UiStatus) => {
    if (!current) return;
    if (status === "normal" && current.annotation?.has_mask) toast.warning("This image has a defect mask but is now marked normal — delete the mask if it is not needed.");
    upsert.mutate(statusToUpsert(current.id, status, current.annotation));
  };

  const go = (delta: number) => {
    if (!items.length || !current) return;
    if (dirty && !window.confirm("You have unsaved mask changes. Discard them?")) return;
    const idx = items.findIndex((i) => i.id === current.id);
    const next = items[Math.max(0, Math.min(items.length - 1, idx + delta))];
    setCurrentId(next.id);
  };
  const select = (id: string) => {
    if (id === currentId) return;
    if (dirty && !window.confirm("You have unsaved mask changes. Discard them?")) return;
    setCurrentId(id);
  };

  useHotkeys({
    n: () => setStatus("normal"),
    a: (e) => {
      if (!e.ctrlKey && !e.metaKey) setStatus("anomalous");
    },
    p: () => setStatus("partial"),
    u: () => setStatus("unannotated"),
    ArrowRight: () => go(1),
    ArrowLeft: () => go(-1),
    ".": () => go(1),
    ",": () => go(-1),
    s: (e) => {
      if (e.ctrlKey || e.metaKey) {
        e.preventDefault();
        saveMask.mutate();
      }
    },
  });

  const s = stats.data;
  const pct = s && s.total ? (100 * s.annotated) / s.total : 0;
  const status = current ? anomalyStatus(current) : "unannotated";
  const defectClasses = classes.data ?? [];

  return (
    <div>
      <PageHeader title={`Anomaly annotation · ${dataset.name}`} subtitle={<span>{back} · status changes save immediately; masks save with the Save button (Ctrl+S)</span>} />
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-[260px_1fr_280px]">
        {/* gallery */}
        <Card bodyClassName="p-2" className="xl:max-h-[calc(100vh-140px)] xl:overflow-auto">
          <div className="mb-2 space-y-2 px-1">
            <ProgressBar value={pct} color="bg-emerald-500" />
            <div className="text-xs text-slate-500">
              {s ? `${s.annotated}/${s.total} annotated · ${s.per_anomaly_label.normal ?? 0} normal · ${s.per_anomaly_label.anomalous ?? 0} anomalous · ${s.with_masks} masks` : "…"}
            </div>
            <Select
              value={query.anomaly_label ?? (query.status === "partial" ? "partial" : query.status === "unannotated" ? "unannotated" : "")}
              aria-label="Status filter"
              onChange={(e) => {
                const v = e.target.value;
                setQuery({
                  offset: 0,
                  limit: PAGE,
                  ...(v === "normal" || v === "anomalous" ? { anomaly_label: v } : v === "partial" ? { status: "partial" } : v === "unannotated" ? { status: "unannotated" } : {}),
                });
              }}
            >
              <option value="">All images</option>
              <option value="unannotated">Unannotated</option>
              <option value="normal">Normal</option>
              <option value="anomalous">Anomalous</option>
              <option value="partial">Partially annotated</option>
            </Select>
          </div>
          {images.isLoading && <Spinner />}
          {images.isError && <ErrorState error={images.error} />}
          {images.data && items.length === 0 && <EmptyState title="No images" />}
          <ul className="space-y-1">
            {items.map((item) => {
              const st = anomalyStatus(item);
              return (
                <li key={item.id}>
                  <button
                    type="button"
                    onClick={() => select(item.id)}
                    data-testid={`anomaly-item-${item.id}`}
                    className={clsx("flex w-full items-center gap-2 rounded p-1 text-left", item.id === currentId ? "bg-indigo-50 ring-1 ring-indigo-300" : "hover:bg-slate-50")}
                  >
                    <img src={apiUrl(item.thumbnail_url)} alt="" className="h-12 w-12 rounded object-cover" loading="lazy" />
                    <div className="min-w-0 flex-1">
                      <div className="truncate text-xs text-slate-700">{item.original_name}</div>
                      <div className="mt-0.5 flex gap-1">
                        <Badge color={STATUS_META[st].color}>{st}</Badge>
                        {item.annotation?.has_mask && <Badge color="violet">mask</Badge>}
                      </div>
                    </div>
                  </button>
                </li>
              );
            })}
          </ul>
          {images.data && images.data.total > PAGE && (
            <div className="mt-2">
              <Pagination offset={query.offset ?? 0} limit={PAGE} total={images.data.total} onChange={(offset) => setQuery((q) => ({ ...q, offset }))} />
            </div>
          )}
        </Card>

        {/* editor */}
        <Card bodyClassName="p-0 h-[calc(100vh-190px)] min-h-[480px]">
          {current ? (
            <MaskEditor
              ref={editor}
              key={current.id}
              imageUrl={apiUrl(current.image_url)}
              maskUrl={current.annotation?.has_mask && current.annotation.mask_url ? apiUrl(current.annotation.mask_url) : null}
              width={current.width}
              height={current.height}
              onDirtyChange={setDirty}
            />
          ) : (
            <div className="p-6 text-sm text-slate-500">Select an image.</div>
          )}
        </Card>

        {/* side panel */}
        <div className="space-y-4">
          <Card title={current?.original_name ?? "Image"}>
            <div className="mb-2 flex items-center justify-between text-sm">
              <span>Status</span>
              <Badge color={STATUS_META[status].color}>{status}</Badge>
            </div>
            <div className="grid grid-cols-2 gap-2">
              {(["normal", "anomalous", "partial", "unannotated"] as UiStatus[]).map((st) => (
                <Button key={st} size="sm" variant={status === st ? "primary" : "secondary"} disabled={!current} onClick={() => setStatus(st)} aria-label={`Mark ${st}`}>
                  {STATUS_META[st].label} <kbd className="text-[10px] opacity-70">{STATUS_META[st].key}</kbd>
                </Button>
              ))}
            </div>
            <div className="mt-3">
              <label className="mb-1 block text-xs font-medium text-slate-600">Defect category</label>
              <Select
                value={current?.annotation?.defect_category ?? ""}
                disabled={!current}
                aria-label="Defect category"
                onChange={(e) =>
                  current &&
                  upsert.mutate({
                    item_id: current.id,
                    defect_category: e.target.value || null,
                    ...(e.target.value && current.annotation?.anomaly_label !== "anomalous" ? { anomaly_label: "anomalous" as const, status: "annotated" as const } : {}),
                  })
                }
              >
                <option value="">— none —</option>
                {defectClasses.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.name}
                  </option>
                ))}
              </Select>
              {defectClasses.length === 0 && <p className="mt-1 text-xs text-slate-400">Add defect categories in the project's “Defect categories” tab.</p>}
            </div>
          </Card>
          <Card title="Mask">
            <div className="flex flex-col gap-2">
              <Button variant="primary" disabled={!current} loading={saveMask.isPending} onClick={() => saveMask.mutate()}>
                <Save className="h-4 w-4" /> Save mask {dirty && "•"}
              </Button>
              <Button disabled={!current} onClick={() => editor.current?.clear()}>
                Clear canvas
              </Button>
              <Button variant="danger" disabled={!current?.annotation?.has_mask} loading={deleteMask.isPending} onClick={() => deleteMask.mutate()}>
                <Trash2 className="h-4 w-4" /> Delete saved mask
              </Button>
              {dirty && <p className="text-xs text-amber-700">Unsaved mask changes</p>}
            </div>
          </Card>
          <Card title="Navigate">
            <div className="flex gap-2">
              <Button onClick={() => go(-1)} disabled={!current}>
                <ChevronLeft className="h-4 w-4" /> Prev
              </Button>
              <Button onClick={() => go(1)} disabled={!current}>
                Next <ChevronRight className="h-4 w-4" />
              </Button>
            </div>
            <ul className="mt-3 space-y-0.5 text-xs text-slate-600">
              <li><kbd>N</kbd>/<kbd>A</kbd>/<kbd>P</kbd>/<kbd>U</kbd> status · <kbd>←</kbd><kbd>→</kbd> navigate</li>
              <li><kbd>B</kbd> brush · <kbd>E</kbd> eraser · <kbd>G</kbd> polygon · <kbd>H</kbd> pan</li>
              <li><kbd>[</kbd>/<kbd>]</kbd> brush size · <kbd>M</kbd> view mode · <kbd>F</kbd> fit</li>
              <li>Wheel zoom · Space+drag / middle-drag pan</li>
              <li><kbd>Ctrl+Z</kbd> undo · <kbd>Ctrl+S</kbd> save mask</li>
            </ul>
          </Card>
        </div>
      </div>
    </div>
  );
}
