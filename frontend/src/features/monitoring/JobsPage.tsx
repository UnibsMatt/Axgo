import { useQuery } from "@tanstack/react-query";
import { Sparkles } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router-dom";
import { Button, Card, ErrorState, PageHeader, Select, Spinner } from "@/components/ui";
import { useEventStream } from "@/hooks/useEventStream";
import { api } from "@/services/api";
import { qk } from "@/services/queryKeys";
import type { JobKind, JobStatus } from "@/types/api";
import { JobsTable } from "./JobsTable";

export function JobsPage() {
  const [status, setStatus] = useState<JobStatus | "">("");
  const [kind, setKind] = useState<JobKind | "">("");
  const [projectId, setProjectId] = useState("");
  const projects = useQuery({ queryKey: qk.projects, queryFn: api.projects.list });
  const q = { status, kind, project_id: projectId || undefined, limit: 200 };
  const jobs = useQuery({ queryKey: qk.jobs(q), queryFn: () => api.training.list(q), refetchInterval: 5000 });
  useEventStream({ topics: ["jobs"] });

  return (
    <div>
      <PageHeader
        title="Jobs"
        subtitle="Training and export jobs across all projects"
        actions={
          <Link to="/training/new">
            <Button variant="primary">
              <Sparkles className="h-4 w-4" /> New training job
            </Button>
          </Link>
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
          <Select className="w-40" value={status} onChange={(e) => setStatus(e.target.value as JobStatus | "")} aria-label="Status filter">
            <option value="">All statuses</option>
            {["queued", "pending", "running", "completed", "failed", "cancelled"].map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </Select>
          <Select className="w-36" value={kind} onChange={(e) => setKind(e.target.value as JobKind | "")} aria-label="Kind filter">
            <option value="">All kinds</option>
            <option value="train">train</option>
            <option value="export">export</option>
          </Select>
        </div>
        {jobs.isLoading && <Spinner />}
        {jobs.isError && <ErrorState error={jobs.error} onRetry={() => jobs.refetch()} />}
        {jobs.data && <JobsTable jobs={jobs.data} showProject={!projectId} />}
      </Card>
    </div>
  );
}
