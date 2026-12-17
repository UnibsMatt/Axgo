import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { Keyboard } from "lucide-react";
import { useEffect, useMemo, useState, type ReactNode } from "react";
import { Button, Card, EmptyState, ErrorState, PageHeader, ProgressBar, Select, Spinner } from "@/components/ui";
import { useHotkeys } from "@/hooks/useHotkeys";
import { useSelection } from "@/hooks/useSelection";
import { api, apiUrl } from "@/services/api";
import { qk } from "@/services/queryKeys";
import { toast } from "@/stores/toast";
import type { Annotation, Dataset, DatasetItem, ImageQuery, LabelClass, Page, Project } from "@/types/api";
import { ImageGrid } from "@/features/datasets/ImageGrid";
import { Pagination } from "@/features/datasets/Pagination";
import { AnnotationBadges } from "@/features/datasets/DatasetPage";
import { ClassManager } from "@/features/projects/ClassManager";

const PAGE = 120;

type LabelOp = { itemIds: string[]; labels: string[]; mode: "set" | "add" | "remove" };

function applyOp(item: DatasetItem, op: LabelOp): DatasetItem {
  if (!op.itemIds.includes(item.id)) return item;
  const current = item.annotation?.labels ?? [];
  const labels = op.mode === "set" ? op.labels : op.mode === "add" ? [...new Set([...current, ...op.labels])] : current.filter((l) => !op.labels.includes(l));
  const annotation: Annotation = {
    id: item.annotation?.id ?? `tmp-${item.id}`,
    item_id: item.id,
    dataset_id: item.dataset_id,
    anomaly_label: null,
    defect_category: null,
    has_mask: false,
    mask_url: null,
    mask_revision: 0,
    ...(item.annotation ?? {}),
    labels,
    status: labels.length ? "annotated" : "unannotated",
    updated_at: new Date().toISOString(),
  };
  return { ...item, annotation };
}

export function ClassificationAnnotator({ dataset, project, back }: { dataset: Dataset; project: Project; back: ReactNode }) {
  const qc = useQueryClient();
  const classes = useQuery({ queryKey: qk.classes(project.id), queryFn: () => api.projects.classes(project.id) });
  const stats = useQuery({ queryKey: qk.stats(dataset.id), queryFn: () => api.datasets.stats(dataset.id) });
  const [query, setQuery] = useState<ImageQuery>({ offset: 0, limit: PAGE });
  const imagesKey = qk.images(dataset.id, query);
  const images = useQuery({ queryKey: imagesKey, queryFn: () => api.datasets.images(dataset.id, query), placeholderData: keepPreviousData });
  const items = useMemo(() => images.data?.items ?? [], [images.data]);
  const ids = useMemo(() => items.map((i) => i.id), [items]);
  const sel = useSelection(ids);
  const [focusId, setFocusId] = useState<string | null>(null);
  const focused = items.find((i) => i.id === focusId) ?? null;
  const classList = classes.data ?? [];

  useEffect(() => {
    if (items.length && (!focusId || !ids.includes(focusId))) setFocusId(items[0].id);
  }, [items, ids, focusId]);

  const label = useMutation({
    mutationFn: async (op: LabelOp) => {
      if (op.itemIds.length === 1 && op.mode === "set") return api.annotations.upsert({ item_id: op.itemIds[0], labels: op.labels });
      return api.annotations.bulk({ item_ids: op.itemIds, labels: op.labels, mode: op.mode });
    },
    onMutate: async (op) => {
      await qc.cancelQueries({ queryKey: imagesKey });
      const prev = qc.getQueryData<Page<DatasetItem>>(imagesKey);
      if (prev) qc.setQueryData<Page<DatasetItem>>(imagesKey, { ...prev, items: prev.items.map((i) => applyOp(i, op)) });
      return { prev };
    },
    onError: (err, _op, ctx) => {
      if (ctx?.prev) qc.setQueryData(imagesKey, ctx.prev);
      toast.error(err);
    },
    onSettled: () => {
      qc.invalidateQueries({ queryKey: qk.stats(dataset.id) });
      qc.invalidateQueries({ queryKey: qk.dataset(dataset.id) });
    },
  });

  const targets = (): string[] => (sel.selected.size > 0 ? [...sel.selected] : focusId ? [focusId] : []);

  const assign = (cls: LabelClass) => {
    const t = targets();
    if (!t.length) return;
    if (!project.multi_label) {
      label.mutate({ itemIds: t, labels: [cls.id], mode: "set" });
      if (sel.selected.size === 0) moveFocus(1);
      return;
    }
    const allHave = t.every((id) => items.find((i) => i.id === id)?.annotation?.labels.includes(cls.id));
    label.mutate({ itemIds: t, labels: [cls.id], mode: allHave ? "remove" : "add" });
  };
  const clearLabels = () => {
    const t = targets();
    if (t.length) label.mutate({ itemIds: t, labels: [], mode: "set" });
  };
  const moveFocus = (delta: number) => {
    if (!ids.length) return;
    const idx = focusId ? ids.indexOf(focusId) : -1;
    const next = Math.max(0, Math.min(ids.length - 1, idx + delta));
    setFocusId(ids[next]);
  };

  const hotkeys: Record<string, (e: KeyboardEvent) => void> = {
    ArrowRight: (e) => {
      e.preventDefault();
      moveFocus(1);
    },
    ArrowLeft: (e) => {
      e.preventDefault();
      moveFocus(-1);
    },
    ArrowDown: (e) => {
      e.preventDefault();
      moveFocus(8);
    },
    ArrowUp: (e) => {
      e.preventDefault();
      moveFocus(-8);
    },
    " ": (e) => {
      e.preventDefault();
      if (focusId) sel.toggle(focusId);
    },
    "0": () => clearLabels(),
    Backspace: () => clearLabels(),
    Escape: () => sel.clear(),
    a: (e) => {
      if (e.ctrlKey || e.metaKey) {
        e.preventDefault();
        sel.selectAll();
      }
    },
  };
  classList.slice(0, 9).forEach((c, i) => {
    hotkeys[String(i + 1)] = () => assign(c);
  });
  useHotkeys(hotkeys);

  const s = stats.data;
  const pct = s && s.total ? (100 * s.annotated) / s.total : 0;
  const setFilter = (patch: Partial<ImageQuery>) => {
    sel.clear();
    setQuery((q) => ({ ...q, ...patch, offset: 0 }));
  };

  return (
    <div>
      <PageHeader
        title={`Classification annotation · ${dataset.name}`}
        subtitle={
          <span>
            {back} · {project.multi_label ? "multi-label" : "single-label"} · changes are saved automatically
          </span>
        }
      />
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-[260px_1fr_340px]">
        {/* Left: progress, filters, classes */}
        <div className="space-y-4">
          <Card title="Progress">
            {s ? (
              <>
                <div className="mb-1 flex justify-between text-sm">
                  <span>
                    {s.annotated} / {s.total}
                  </span>
                  <span>{pct.toFixed(0)}%</span>
                </div>
                <ProgressBar value={pct} color="bg-emerald-500" />
                <ul className="mt-3 space-y-1 text-xs">
                  {classList.map((c) => (
                    <li key={c.id} className="flex items-center justify-between">
                      <span className="flex items-center gap-1.5">
                        <span className="h-2.5 w-2.5 rounded-sm" style={{ backgroundColor: c.color }} />
                        {c.name}
                      </span>
                      <span className="text-slate-500">{s.per_class[c.name] ?? s.per_class[c.id] ?? 0}</span>
                    </li>
                  ))}
                </ul>
              </>
            ) : (
              <Spinner />
            )}
          </Card>
          <Card title="Filters">
            <div className="space-y-2">
              <Select value={query.status ?? ""} onChange={(e) => setFilter({ status: e.target.value as ImageQuery["status"] })} aria-label="Annotation status filter">
                <option value="">All images</option>
                <option value="unannotated">Unannotated</option>
                <option value="annotated">Annotated</option>
              </Select>
              <Select value={query.class_id ?? ""} onChange={(e) => setFilter({ class_id: e.target.value })} aria-label="Class filter">
                <option value="">Any class</option>
                {classList.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.name}
                  </option>
                ))}
              </Select>
            </div>
          </Card>
          <Card title="Classes">{classes.data ? <ClassManager projectId={project.id} classes={classList} compact /> : <Spinner />}</Card>
        </div>

        {/* Center: gallery */}
        <Card bodyClassName="p-3">
          <div className="mb-2 flex flex-wrap items-center gap-2 text-sm">
            <span className="text-slate-600">{sel.selected.size > 0 ? `${sel.selected.size} selected — labels apply to the selection` : "Labels apply to the focused image"}</span>
            <div className="ml-auto flex gap-1">
              <Button size="sm" variant="ghost" onClick={sel.selectAll}>
                Select all
              </Button>
              <Button size="sm" variant="ghost" onClick={sel.clear} disabled={!sel.selected.size}>
                Clear selection
              </Button>
            </div>
          </div>
          {images.isLoading && <Spinner />}
          {images.isError && <ErrorState error={images.error} />}
          {images.data && items.length === 0 && <EmptyState title="No images match" description="Upload images or change the filters." />}
          {items.length > 0 && (
            <>
              <ImageGrid
                items={items}
                selected={sel.selected}
                focusedId={focusId}
                size={120}
                onItemClick={(item, e) => {
                  setFocusId(item.id);
                  if (e.shiftKey || e.ctrlKey || e.metaKey) sel.click(item.id, e);
                  else if (sel.selected.size) sel.clear();
                }}
                renderBadges={(item) => <AnnotationBadges item={item} classes={classList} taskType="classification" />}
              />
              <div className="mt-3">
                <Pagination offset={query.offset ?? 0} limit={PAGE} total={images.data?.total ?? 0} onChange={(offset) => setQuery((q) => ({ ...q, offset }))} />
              </div>
            </>
          )}
        </Card>

        {/* Right: preview + assign */}
        <div className="space-y-4">
          <Card title="Assign">
            {classList.length === 0 ? (
              <div className="text-sm text-slate-500">Create classes first.</div>
            ) : (
              <div className="grid grid-cols-2 gap-2">
                {classList.map((c, i) => {
                  const active = focused?.annotation?.labels.includes(c.id) && sel.selected.size === 0;
                  return (
                    <button
                      key={c.id}
                      onClick={() => assign(c)}
                      className={clsx("flex items-center gap-2 rounded-md border px-2 py-1.5 text-left text-sm", active ? "border-transparent text-white" : "border-slate-200 hover:bg-slate-50")}
                      style={active ? { backgroundColor: c.color } : undefined}
                    >
                      <span className="h-3 w-3 shrink-0 rounded-sm" style={{ backgroundColor: c.color }} />
                      <span className="flex-1 truncate">{c.name}</span>
                      {i < 9 && <kbd className="rounded border border-slate-300 bg-white px-1 text-[10px] text-slate-500">{i + 1}</kbd>}
                    </button>
                  );
                })}
                <Button size="sm" onClick={clearLabels} className="col-span-2">
                  Clear labels <kbd className="ml-1 text-[10px]">0</kbd>
                </Button>
              </div>
            )}
          </Card>
          <Card title={focused?.original_name ?? "Preview"}>
            {focused ? (
              <div>
                <div className="checkerboard flex items-center justify-center rounded">
                  <img src={apiUrl(focused.image_url)} alt={focused.original_name} className="max-h-80 object-contain" />
                </div>
                <div className="mt-2 flex flex-wrap gap-1">
                  <AnnotationBadges item={focused} classes={classList} taskType="classification" />
                </div>
                <div className="mt-1 text-xs text-slate-500">
                  {focused.width}×{focused.height} · split {focused.split}
                </div>
              </div>
            ) : (
              <div className="text-sm text-slate-500">No image selected</div>
            )}
          </Card>
          <Card title={<span className="flex items-center gap-1"><Keyboard className="h-4 w-4" /> Shortcuts</span>}>
            <ul className="space-y-0.5 text-xs text-slate-600">
              <li><kbd>1</kbd>–<kbd>9</kbd> assign class {project.multi_label ? "(toggle)" : "and advance"}</li>
              <li><kbd>0</kbd> / <kbd>Backspace</kbd> clear labels</li>
              <li><kbd>←</kbd><kbd>→</kbd><kbd>↑</kbd><kbd>↓</kbd> move focus</li>
              <li><kbd>Space</kbd> toggle selection · <kbd>Ctrl/Cmd+A</kbd> select all · <kbd>Esc</kbd> clear</li>
              <li>Shift-click range · Ctrl/Cmd-click toggle</li>
            </ul>
          </Card>
        </div>
      </div>
    </div>
  );
}
