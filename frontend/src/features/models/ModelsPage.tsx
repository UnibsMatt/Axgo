import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { GitCompare, Star } from "lucide-react";
import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { Button, Card, ErrorState, PageHeader, Select, Spinner } from "@/components/ui";
import { api } from "@/services/api";
import { qk } from "@/services/queryKeys";
import { toast } from "@/stores/toast";
import type { ModelStatus, TaskType } from "@/types/api";
import { ModelsTable } from "./ModelsTable";

export function ModelsPage() {
  const qc = useQueryClient();
  const navigate = useNavigate();
  const [projectId, setProjectId] = useState("");
  const [family, setFamily] = useState<TaskType | "">("");
  const [status, setStatus] = useState<ModelStatus | "">("");
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const projects = useQuery({ queryKey: qk.projects, queryFn: api.projects.list });
  const q = { project_id: projectId || undefined, family, status };
  const models = useQuery({ queryKey: qk.models(q), queryFn: () => api.models.list(q) });

  const promote = useMutation({
    mutationFn: (id: string) => api.models.promote(id),
    onSuccess: (m) => {
      toast.success(`${m.name} v${m.version} promoted to production`);
      qc.invalidateQueries({ queryKey: qk.modelsAll });
    },
  });

  const toggle = (id: string) =>
    setSelected((s) => {
      const n = new Set(s);
      if (n.has(id)) n.delete(id);
      else n.add(id);
      return n;
    });

  return (
    <div>
      <PageHeader
        title="Model registry"
        subtitle="Trained model versions, their metrics, evaluation reports and exports"
        actions={
          <Button disabled={selected.size < 2} onClick={() => navigate(`/models/compare?ids=${[...selected].join(",")}`)}>
            <GitCompare className="h-4 w-4" /> Compare ({selected.size})
          </Button>
        }
      />
      <Card>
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
          <Select className="w-40" value={status} onChange={(e) => setStatus(e.target.value as ModelStatus | "")} aria-label="Status filter">
            <option value="">All statuses</option>
            <option value="production">production</option>
            <option value="staged">staged</option>
            <option value="archived">archived</option>
          </Select>
        </div>
        {models.isLoading && <Spinner />}
        {models.isError && <ErrorState error={models.error} onRetry={() => models.refetch()} />}
        {models.data && (
          <ModelsTable
            models={models.data}
            selected={selected}
            onToggle={toggle}
            actions={(m) =>
              m.status !== "production" ? (
                <Button size="sm" onClick={() => promote.mutate(m.id)} loading={promote.isPending && promote.variables === m.id} aria-label={`Promote ${m.name} v${m.version}`}>
                  <Star className="h-3.5 w-3.5" /> Promote
                </Button>
              ) : null
            }
          />
        )}
      </Card>
    </div>
  );
}
