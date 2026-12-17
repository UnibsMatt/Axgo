import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Card } from "@/components/ui";
import { formatMetric, humanize } from "@/services/format";
import type { MetricPoint } from "@/types/api";

const COLORS = ["#6366f1", "#f59e0b", "#10b981", "#ef4444", "#06b6d4", "#a855f7", "#84cc16", "#ec4899"];

const GROUPS: { id: string; title: string; match: (k: string) => boolean }[] = [
  { id: "loss", title: "Loss", match: (k) => /loss/i.test(k) },
  { id: "anomaly", title: "Anomaly detection", match: (k) => /auroc|aupro|auprc|pro\b|image_|pixel_|threshold|anomaly/i.test(k) },
  { id: "segmentation", title: "Segmentation (IoU / Dice)", match: (k) => /iou|dice|pixel_accuracy/i.test(k) },
  { id: "classification", title: "Accuracy / precision / recall / F1", match: (k) => /accuracy|precision|recall|f1/i.test(k) },
  { id: "lr", title: "Learning rate", match: (k) => /(^|_)lr$|learning_rate/i.test(k) },
  { id: "resources", title: "Resources", match: (k) => /gpu|mem|time|throughput/i.test(k) },
];

export function groupMetricKeys(keys: string[]): { id: string; title: string; keys: string[] }[] {
  const out = new Map<string, { id: string; title: string; keys: string[] }>();
  for (const k of keys) {
    const g = GROUPS.find((x) => x.match(k)) ?? { id: "other", title: "Other metrics", match: () => true };
    if (!out.has(g.id)) out.set(g.id, { id: g.id, title: g.title, keys: [] });
    out.get(g.id)!.keys.push(k);
  }
  const order = [...GROUPS.map((g) => g.id), "other"];
  return [...out.values()].sort((a, b) => order.indexOf(a.id) - order.indexOf(b.id));
}

/** Merge metric points into chart rows keyed by epoch (or step, or arrival order). */
export function toRows(history: MetricPoint[]): { x: number; [k: string]: number }[] {
  const rows = new Map<number, { x: number; [k: string]: number }>();
  history.forEach((p, i) => {
    const x = p.epoch ?? p.step ?? i;
    const row = rows.get(x) ?? { x };
    for (const [k, v] of Object.entries(p.values ?? {})) if (typeof v === "number" && Number.isFinite(v)) row[k] = v;
    rows.set(x, row);
  });
  return [...rows.values()].sort((a, b) => a.x - b.x);
}

export function MetricCharts({ history }: { history: MetricPoint[] }) {
  const rows = toRows(history);
  const keys = [...new Set(rows.flatMap((r) => Object.keys(r).filter((k) => k !== "x")))];
  if (keys.length === 0) return <div className="text-sm text-slate-500">No metrics reported yet.</div>;
  const xLabel = history.some((p) => p.epoch !== null && p.epoch !== undefined) ? "epoch" : "step";
  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-2" data-testid="metric-charts">
      {groupMetricKeys(keys).map((g) => {
        const groupRows = rows.filter((r) => g.keys.some((k) => k in r));
        return (
          <Card key={g.id} title={g.title}>
            {groupRows.length <= 1 ? (
              <dl className="grid grid-cols-2 gap-2 text-sm">
                {g.keys.map((k) => (
                  <div key={k} className="rounded bg-slate-50 p-2">
                    <dt className="text-xs text-slate-500">{humanize(k)}</dt>
                    <dd className="font-semibold">{formatMetric(groupRows[0]?.[k])}</dd>
                  </div>
                ))}
              </dl>
            ) : (
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={groupRows}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="x" tick={{ fontSize: 11 }} label={{ value: xLabel, position: "insideBottomRight", offset: -2, fontSize: 11 }} />
                    <YAxis tick={{ fontSize: 11 }} width={48} tickFormatter={(v: number) => formatMetric(v)} />
                    <Tooltip formatter={(v: number) => formatMetric(v)} labelFormatter={(l) => `${xLabel} ${l}`} />
                    <Legend />
                    {g.keys.map((k, i) => (
                      <Line key={k} type="monotone" dataKey={k} name={k} stroke={COLORS[i % COLORS.length]} strokeDasharray={k.startsWith("val") ? undefined : k.startsWith("train") ? "5 3" : undefined} dot={groupRows.length < 30} connectNulls isAnimationActive={false} />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            )}
          </Card>
        );
      })}
    </div>
  );
}
