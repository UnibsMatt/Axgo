import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router-dom";
import { Badge, Card, EmptyState, ErrorState, Notice, PageHeader, Select, Spinner, StatusBadge } from "@/components/ui";
import { useEventStream } from "@/hooks/useEventStream";
import { api } from "@/services/api";
import { qk } from "@/services/queryKeys";
import type { TaskType } from "@/types/api";
import { ExportsSection } from "./ExportsSection";

export function ExportCenterPage() {
  const [projectId, setProjectId] = useState("");
  const [family, setFamily] = useState<TaskType | "">("");
  const projects = useQuery({ queryKey: qk.projects, queryFn: api.projects.list });
  const q = { project_id: projectId || undefined, family };
  const models = useQuery({ queryKey: qk.models(q), queryFn: () => api.models.list(q) });
  useEventStream({ topics: ["exports"] });

  return (
    <div>
      <PageHeader title="Export center" subtitle="Package trained models for deployment. ONNX is the standard format; every export includes a manifest.json." />
      <div className="mb-4">
        <Notice tone="info">
          Exports are validated (model checks, input shape/dtype, output schema and numerical parity with the source framework) and can be loaded
          with the <code>vision-runtime</code> Python package: <code>VisionModel.load(&quot;./export_dir&quot;).predict(&quot;image.jpg&quot;)</code>.
        </Notice>
      </div>
      <div className="mb-3 flex flex-wrap gap-2">
        <Select className="w-48" value={projectId} onChange={(e) => setProjectId(e.target.value)} aria-label="Project filter">
          <option value="">All projects</option>
          {projects.data?.map((p) => (
            <option key={p.id} value={p.id}>
              {p.name}
            </option>
          ))}
        </Select>
        <Select className="w-44" value={family} onChange={(e) => setFamily(e.target.value as TaskType | "")} aria-label="Family filter">
          <option value="">All families</option>
          <option value="classification">classification</option>
          <option value="anomaly">anomaly</option>
          <option value="segmentation">segmentation</option>
        </Select>
      </div>
      {models.isLoading && <Spinner />}
      {models.isError && <ErrorState error={models.error} />}
      {models.data?.length === 0 && <EmptyState title="No trained models" description="Train a model first; it will appear here for export." />}
      <div className="space-y-4">
        {models.data?.map((m) => (
          <Card
            key={m.id}
            title={
              <span className="flex items-center gap-2">
                <Link className="text-indigo-600" to={`/models/${m.id}`}>
                  {m.name} v{m.version}
                </Link>
                <Badge>{m.family}</Badge>
                <span className="text-xs font-normal text-slate-500">{m.architecture}</span>
                <StatusBadge status={m.status} />
              </span>
            }
          >
            <ExportsSection model={m} compact />
          </Card>
        ))}
      </div>
    </div>
  );
}
