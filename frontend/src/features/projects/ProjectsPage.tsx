import { useQuery } from "@tanstack/react-query";
import { Plus } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router-dom";
import { Badge, Button, EmptyState, ErrorState, PageHeader, Spinner } from "@/components/ui";
import { api } from "@/services/api";
import { formatDate } from "@/services/format";
import { qk } from "@/services/queryKeys";
import { CreateProjectModal } from "./CreateProjectModal";

export const taskColor = { classification: "indigo", anomaly: "amber", segmentation: "violet" } as const;

export function ProjectsPage() {
  const projects = useQuery({ queryKey: qk.projects, queryFn: api.projects.list });
  const [open, setOpen] = useState(false);

  return (
    <div>
      <PageHeader
        title="Projects"
        subtitle="Each project has a task type, classes, datasets, training runs and model versions"
        actions={
          <Button variant="primary" onClick={() => setOpen(true)}>
            <Plus className="h-4 w-4" /> New project
          </Button>
        }
      />
      {projects.isLoading && <Spinner />}
      {projects.isError && <ErrorState error={projects.error} onRetry={() => projects.refetch()} />}
      {projects.data && projects.data.length === 0 && (
        <EmptyState
          title="No projects yet"
          description="Create a classification, anomaly detection or segmentation project to start."
          action={
            <Button variant="primary" onClick={() => setOpen(true)}>
              Create project
            </Button>
          }
        />
      )}
      <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
        {projects.data?.map((p) => (
          <Link key={p.id} to={`/projects/${p.id}`} className="rounded-lg border border-slate-200 bg-white p-4 shadow-sm hover:border-indigo-300 hover:shadow">
            <div className="flex items-start justify-between gap-2">
              <div className="font-semibold text-slate-900">{p.name}</div>
              <Badge color={taskColor[p.task_type]}>{p.task_type}</Badge>
            </div>
            {p.description && <div className="mt-1 line-clamp-2 text-sm text-slate-500">{p.description}</div>}
            {p.stats && (
              <div className="mt-3 grid grid-cols-3 gap-2 text-xs text-slate-600">
                <div>
                  <div className="font-semibold text-slate-900">{p.stats.images}</div>images
                </div>
                <div>
                  <div className="font-semibold text-slate-900">
                    {p.stats.images ? Math.round((100 * p.stats.annotated) / p.stats.images) : 0}%
                  </div>
                  annotated
                </div>
                <div>
                  <div className="font-semibold text-slate-900">{p.stats.models}</div>models
                </div>
              </div>
            )}
            <div className="mt-3 text-xs text-slate-400">
              {p.multi_label && "multi-label · "}created {formatDate(p.created_at)}
            </div>
          </Link>
        ))}
      </div>
      <CreateProjectModal open={open} onClose={() => setOpen(false)} />
    </div>
  );
}
