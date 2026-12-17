import { useMutation, useQueryClient } from "@tanstack/react-query";
import { FileArchive, FolderUp, ImagePlus, Upload } from "lucide-react";
import { useRef, useState } from "react";
import { Button, Card, Field, Notice, ProgressBar, Select } from "@/components/ui";
import { api, fileRelativePath } from "@/services/api";
import { formatBytes } from "@/services/format";
import { qk } from "@/services/queryKeys";
import { toast } from "@/stores/toast";
import type { ImportFormat, Split, TaskType, UploadReport } from "@/types/api";

const FORMATS: Record<TaskType, { value: ImportFormat; label: string }[]> = {
  classification: [
    { value: "auto", label: "Auto-detect" },
    { value: "images", label: "Plain images (unlabelled)" },
    { value: "imagefolder", label: "ImageFolder (sub-folder = class)" },
  ],
  anomaly: [
    { value: "auto", label: "Auto-detect" },
    { value: "images", label: "Plain images (unlabelled)" },
    { value: "anomalib_folder", label: "Anomalib folder (good/, <defect>/, ground_truth/)" },
  ],
  segmentation: [
    { value: "auto", label: "Auto-detect" },
    { value: "images", label: "Plain images (no masks)" },
    { value: "segmentation_pairs", label: "Image/mask pairs (images/, masks/)" },
  ],
};

// Batches keep individual requests reasonably small for very large folder uploads.
const BATCH_BYTES = 256 * 1024 * 1024;

function batchFiles(files: File[]): File[][] {
  const batches: File[][] = [];
  let cur: File[] = [];
  let size = 0;
  for (const f of files) {
    if (cur.length && (size + f.size > BATCH_BYTES || f.name.toLowerCase().endsWith(".zip"))) {
      batches.push(cur);
      cur = [];
      size = 0;
    }
    cur.push(f);
    size += f.size;
  }
  if (cur.length) batches.push(cur);
  return batches;
}

function mergeReports(a: UploadReport, b: UploadReport): UploadReport {
  return {
    added: a.added + b.added,
    duplicates: a.duplicates + b.duplicates,
    skipped: [...a.skipped, ...b.skipped],
    labels_created: [...new Set([...a.labels_created, ...b.labels_created])],
    annotations_imported: a.annotations_imported + b.annotations_imported,
  };
}

export function UploadPanel({ datasetId, projectId, taskType }: { datasetId: string; projectId: string; taskType: TaskType }) {
  const qc = useQueryClient();
  const [files, setFiles] = useState<File[]>([]);
  const [format, setFormat] = useState<ImportFormat>("auto");
  const [split, setSplit] = useState<Split | "">("");
  const [progress, setProgress] = useState(0);
  const [report, setReport] = useState<UploadReport | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const imagesRef = useRef<HTMLInputElement>(null);
  const folderRef = useRef<HTMLInputElement | null>(null);
  const zipRef = useRef<HTMLInputElement>(null);

  const upload = useMutation({
    mutationFn: async () => {
      const batches = batchFiles(files);
      const total = files.reduce((s, f) => s + f.size, 0) || 1;
      let done = 0;
      let merged: UploadReport = { added: 0, duplicates: 0, skipped: [], labels_created: [], annotations_imported: 0 };
      for (const batch of batches) {
        const bytes = batch.reduce((s, f) => s + f.size, 0);
        const r = await api.datasets.upload(datasetId, batch, format, split || undefined, (f) => setProgress((done + f * bytes) / total));
        done += bytes;
        merged = mergeReports(merged, r);
      }
      return merged;
    },
    onSuccess: (r) => {
      setReport(r);
      setFiles([]);
      toast.success(`Uploaded: ${r.added} added, ${r.duplicates} duplicates`);
      qc.invalidateQueries({ queryKey: ["dataset", datasetId] });
      qc.invalidateQueries({ queryKey: qk.dataset(datasetId) });
      qc.invalidateQueries({ queryKey: qk.classes(projectId) });
      qc.invalidateQueries({ queryKey: qk.datasets(projectId) });
    },
    onError: (e) => toast.error(e),
  });

  const addFiles = (list: FileList | null) => {
    if (!list) return;
    setReport(null);
    setProgress(0);
    setFiles((prev) => [...prev, ...Array.from(list)]);
  };
  const totalSize = files.reduce((s, f) => s + f.size, 0);

  return (
    <Card title="Upload">
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          addFiles(e.dataTransfer.files);
        }}
        className={`rounded-lg border-2 border-dashed p-6 text-center ${dragOver ? "border-indigo-400 bg-indigo-50" : "border-slate-300"}`}
      >
        <Upload className="mx-auto h-6 w-6 text-slate-400" />
        <div className="mt-2 text-sm text-slate-600">Drop images or ZIP archives here, or choose:</div>
        <div className="mt-3 flex flex-wrap justify-center gap-2">
          <Button onClick={() => imagesRef.current?.click()}>
            <ImagePlus className="h-4 w-4" /> Images
          </Button>
          <Button onClick={() => folderRef.current?.click()}>
            <FolderUp className="h-4 w-4" /> Folder
          </Button>
          <Button onClick={() => zipRef.current?.click()}>
            <FileArchive className="h-4 w-4" /> ZIP
          </Button>
        </div>
        <input ref={imagesRef} type="file" multiple accept="image/*" hidden data-testid="upload-images" onChange={(e) => addFiles(e.target.files)} />
        <input
          ref={(el) => {
            folderRef.current = el;
            if (el) {
              el.setAttribute("webkitdirectory", "");
              el.setAttribute("directory", "");
            }
          }}
          type="file"
          multiple
          hidden
          data-testid="upload-folder"
          onChange={(e) => addFiles(e.target.files)}
        />
        <input ref={zipRef} type="file" accept=".zip,application/zip" multiple hidden data-testid="upload-zip" onChange={(e) => addFiles(e.target.files)} />
      </div>

      <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-2">
        <Field label="Import format" hint="Folder structure is used to import labels/masks when present">
          <Select value={format} onChange={(e) => setFormat(e.target.value as ImportFormat)} aria-label="Import format">
            {FORMATS[taskType].map((f) => (
              <option key={f.value} value={f.value}>
                {f.label}
              </option>
            ))}
          </Select>
        </Field>
        <Field label="Assign split">
          <Select value={split} onChange={(e) => setSplit(e.target.value as Split | "")} aria-label="Assign split">
            <option value="">Keep unassigned / from archive</option>
            <option value="train">train</option>
            <option value="val">val</option>
            <option value="test">test</option>
          </Select>
        </Field>
      </div>

      {files.length > 0 && (
        <div className="mt-3 rounded-md bg-slate-50 p-3 text-sm">
          <div className="flex items-center justify-between">
            <span>
              {files.length} file(s) selected · {formatBytes(totalSize)}
            </span>
            <Button size="sm" variant="ghost" onClick={() => setFiles([])} disabled={upload.isPending}>
              Clear
            </Button>
          </div>
          <ul className="mt-1 max-h-28 overflow-auto text-xs text-slate-500">
            {files.slice(0, 50).map((f, i) => (
              <li key={i}>{fileRelativePath(f)}</li>
            ))}
            {files.length > 50 && <li>… and {files.length - 50} more</li>}
          </ul>
        </div>
      )}

      {upload.isPending && <ProgressBar className="mt-3" value={progress * 100} />}

      <div className="mt-3 flex justify-end">
        <Button variant="primary" disabled={files.length === 0} loading={upload.isPending} onClick={() => upload.mutate()}>
          Upload {files.length > 0 ? `${files.length} file(s)` : ""}
        </Button>
      </div>

      {report && (
        <div className="mt-3 space-y-2" data-testid="upload-report">
          <Notice tone="info">
            Added <b>{report.added}</b> · duplicates {report.duplicates} · annotations imported {report.annotations_imported}
            {report.labels_created.length > 0 && <> · new classes: {report.labels_created.join(", ")}</>}
          </Notice>
          {report.skipped.length > 0 && (
            <Notice tone="warning">
              Skipped {report.skipped.length}:
              <ul className="mt-1 max-h-24 overflow-auto text-xs">
                {report.skipped.slice(0, 100).map((s, i) => (
                  <li key={i}>
                    {s.name} — {s.reason}
                  </li>
                ))}
              </ul>
            </Notice>
          )}
        </div>
      )}
    </Card>
  );
}
