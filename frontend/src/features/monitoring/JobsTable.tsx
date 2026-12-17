import { Link } from "react-router-dom";
import { EmptyState, ProgressBar, StatusBadge, Table, td, th } from "@/components/ui";
import { formatDate, formatDuration, formatMetric, jobDurationSeconds } from "@/services/format";
import type { Job } from "@/types/api";

export function JobsTable({ jobs, showProject }: { jobs: Job[]; showProject?: boolean }) {
  if (jobs.length === 0) return <EmptyState title="No jobs" description="Training and export jobs will appear here." />;
  return (
    <Table>
      <thead>
        <tr>
          <th className={th}>Job</th>
          <th className={th}>Kind</th>
          <th className={th}>Model</th>
          {showProject && <th className={th}>Project</th>}
          <th className={th}>Status</th>
          <th className={th}>Progress</th>
          <th className={th}>Key metric</th>
          <th className={th}>Device</th>
          <th className={th}>Duration</th>
          <th className={th}>Created</th>
        </tr>
      </thead>
      <tbody className="divide-y divide-slate-100">
        {jobs.map((j) => {
          const [mk, mv] = pickKeyMetric(j.latest_metrics ?? {});
          return (
            <tr key={j.id} className="hover:bg-slate-50">
              <td className={td}>
                <Link className="font-medium text-indigo-600" to={`/jobs/${j.id}`}>
                  {j.name || j.id.slice(0, 8)}
                </Link>
              </td>
              <td className={td}>{j.kind}</td>
              <td className={td}>
                {j.family}/{j.architecture}
              </td>
              {showProject && <td className={`${td} text-xs`}>{j.project_id.slice(0, 8)}</td>}
              <td className={td}>
                <StatusBadge status={j.status} />
              </td>
              <td className={`${td} w-36`}>
                <ProgressBar value={j.progress?.percent ?? (j.status === "completed" ? 100 : 0)} />
                {j.progress?.total_epochs ? (
                  <div className="mt-0.5 text-xs text-slate-500">
                    epoch {j.progress.epoch ?? 0}/{j.progress.total_epochs}
                  </div>
                ) : null}
              </td>
              <td className={`${td} text-xs`}>{mk ? `${mk}: ${formatMetric(mv)}` : "—"}</td>
              <td className={td}>{j.device ?? j.config?.hardware?.device ?? "—"}</td>
              <td className={td}>{formatDuration(jobDurationSeconds(j))}</td>
              <td className={`${td} text-xs`}>{formatDate(j.created_at)}</td>
            </tr>
          );
        })}
      </tbody>
    </Table>
  );
}

const PREFERRED = ["val_f1", "val_accuracy", "image_AUROC", "image_auroc", "val_mean_iou", "mean_iou", "f1", "accuracy", "val_loss", "train_loss"];

export function pickKeyMetric(metrics: Record<string, number>): [string | null, number | null] {
  for (const k of PREFERRED) if (k in metrics) return [k, metrics[k]];
  const first = Object.keys(metrics)[0];
  return first ? [first, metrics[first]] : [null, null];
}
