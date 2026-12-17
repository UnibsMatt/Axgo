import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { Badge, EmptyState, StatusBadge, Table, td, th } from "@/components/ui";
import { formatDate, formatMetric } from "@/services/format";
import type { ModelVersion } from "@/types/api";
import { pickKeyMetric } from "@/features/monitoring/JobsTable";

export function ModelsTable({ models, selected, onToggle, actions }: { models: ModelVersion[]; selected?: Set<string>; onToggle?: (id: string) => void; actions?: (m: ModelVersion) => ReactNode }) {
  if (models.length === 0) return <EmptyState title="No trained models" description="Models are registered automatically when a training job completes." />;
  return (
    <Table>
      <thead>
        <tr>
          {onToggle && <th className={th} />}
          <th className={th}>Model</th>
          <th className={th}>Version</th>
          <th className={th}>Family / architecture</th>
          <th className={th}>Framework</th>
          <th className={th}>Key metric</th>
          <th className={th}>Exports</th>
          <th className={th}>Status</th>
          <th className={th}>Created</th>
          {actions && <th className={th} />}
        </tr>
      </thead>
      <tbody className="divide-y divide-slate-100">
        {models.map((m) => {
          const metrics = { ...(m.metrics ?? {}), ...(m.evaluation?.metrics ?? {}) };
          const [k, v] = pickKeyMetric(metrics);
          return (
            <tr key={m.id} className="hover:bg-slate-50">
              {onToggle && (
                <td className={td}>
                  <input type="checkbox" aria-label={`Select ${m.name} v${m.version}`} checked={selected?.has(m.id) ?? false} onChange={() => onToggle(m.id)} />
                </td>
              )}
              <td className={td}>
                <Link className="font-medium text-indigo-600" to={`/models/${m.id}`}>
                  {m.name}
                </Link>
              </td>
              <td className={td}>v{m.version}</td>
              <td className={td}>
                {m.family}/{m.architecture}
              </td>
              <td className={td}>{m.framework}</td>
              <td className={`${td} text-xs`}>{k ? `${k}: ${formatMetric(v)}` : "—"}</td>
              <td className={td}>
                <div className="flex flex-wrap gap-1">
                  {m.exports.filter((e) => e.status === "completed").map((e) => (
                    <Badge key={e.id} color="green">
                      {e.format}
                    </Badge>
                  ))}
                  {m.exports.filter((e) => e.status === "completed").length === 0 && <span className="text-xs text-slate-400">none</span>}
                </div>
              </td>
              <td className={td}>
                <StatusBadge status={m.status} />
              </td>
              <td className={`${td} text-xs`}>{formatDate(m.created_at)}</td>
              {actions && <td className={td}>{actions(m)}</td>}
            </tr>
          );
        })}
      </tbody>
    </Table>
  );
}
