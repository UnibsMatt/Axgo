import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Card, EmptyState, ErrorState, PageHeader, Select, Spinner, StatusBadge, Table, td, th } from "@/components/ui";
import { api } from "@/services/api";
import { formatMetric } from "@/services/format";
import { qk } from "@/services/queryKeys";

const COLORS = ["#6366f1", "#f59e0b", "#10b981", "#ef4444", "#06b6d4", "#a855f7"];

export function ComparePage() {
  const [params] = useSearchParams();
  const ids = (params.get("ids") ?? "").split(",").filter(Boolean);
  const cmp = useQuery({ queryKey: qk.compare(ids), queryFn: () => api.models.compare(ids), enabled: ids.length > 0 });
  const [metric, setMetric] = useState("");

  if (ids.length < 2) return <EmptyState title="Select at least two models" description="Pick models in the registry and click Compare." action={<Link className="text-indigo-600" to="/models">Model registry</Link>} />;
  if (cmp.isLoading) return <Spinner />;
  if (cmp.isError) return <ErrorState error={cmp.error} />;
  const { models, metric_keys } = cmp.data!;
  const value = (m: (typeof models)[number], k: string) => m.evaluation?.metrics?.[k] ?? m.metrics?.[k];
  const chartKeys = metric ? [metric] : metric_keys.filter((k) => !/loss|time|lr|mem/i.test(k)).slice(0, 6);
  const chartData = models.map((m) => ({ name: `${m.name} v${m.version}`, ...Object.fromEntries(chartKeys.map((k) => [k, value(m, k) ?? null])) }));

  return (
    <div>
      <PageHeader title="Compare model versions" subtitle={`${models.length} models`} />
      <Card title="Metrics">
        <Table>
          <thead>
            <tr>
              <th className={th}>Metric</th>
              {models.map((m) => (
                <th key={m.id} className={th}>
                  <Link className="text-indigo-600" to={`/models/${m.id}`}>
                    {m.name} v{m.version}
                  </Link>
                  <div className="font-normal normal-case">
                    {m.architecture} <StatusBadge status={m.status} />
                  </div>
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {metric_keys.map((k) => {
              const vals = models.map((m) => value(m, k));
              const nums = vals.filter((v): v is number => typeof v === "number");
              const higherBetter = !/loss|error|time/i.test(k);
              const best = nums.length ? (higherBetter ? Math.max(...nums) : Math.min(...nums)) : null;
              return (
                <tr key={k}>
                  <td className={`${td} font-medium`}>{k}</td>
                  {vals.map((v, i) => (
                    <td key={i} className={`${td} ${v === best && nums.length > 1 ? "font-semibold text-emerald-700" : ""}`}>
                      {formatMetric(v)}
                    </td>
                  ))}
                </tr>
              );
            })}
          </tbody>
        </Table>
      </Card>
      <Card
        title="Chart"
        className="mt-4"
        actions={
          <Select className="w-56" value={metric} onChange={(e) => setMetric(e.target.value)} aria-label="Metric">
            <option value="">Key metrics</option>
            {metric_keys.map((k) => (
              <option key={k} value={k}>
                {k}
              </option>
            ))}
          </Select>
        }
      >
        <div className="h-72">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="name" tick={{ fontSize: 11 }} />
              <YAxis tick={{ fontSize: 11 }} width={48} />
              <Tooltip formatter={(v: number) => formatMetric(v)} />
              <Legend />
              {chartKeys.map((k, i) => (
                <Bar key={k} dataKey={k} fill={COLORS[i % COLORS.length]} isAnimationActive={false} />
              ))}
            </BarChart>
          </ResponsiveContainer>
        </div>
      </Card>
    </div>
  );
}
