import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Database, Plus, Sparkles, Trash2 } from "lucide-react";
import { useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { Badge, Button, Card, ConfirmDialog, EmptyState, ErrorState, Field, Input, Modal, PageHeader, ProgressBar, Spinner, Tabs, Toggle } from "@/components/ui";
import { api } from "@/services/api";
import { formatDate } from "@/services/format";
import { qk } from "@/services/queryKeys";
import { toast } from "@/stores/toast";
import { JobsTable } from "@/features/monitoring/JobsTable";
import { ModelsTable } from "@/features/models/ModelsTable";
import { ClassManager } from "./ClassManager";
import { taskColor } from "./ProjectsPage";

type Tab = "datasets" | "classes" | "training" | "models" | "settings";

export function ProjectDetailPage() {
  const { projectId = "" } = useParams();
  const [tab, setTab] = useState<Tab>("datasets");
  const project = useQuery({ queryKey: qk.project(projectId), queryFn: () => api.projects.get(projectId) });
  const classes = useQuery({ queryKey: qk.classes(projectId), queryFn: () => api.projects.classes(projectId) });

  if (project.isLoading) return <Spinner />;
  if (project.isError) return <ErrorState error={project.error} onRetry={() => project.refetch()} />;
  const p = project.data!;
  const noun = p.task_type === "anomaly" ? "defect category" : "class";

  return (
    <div>
      <PageHeader
        title={
          <span className="flex items-center gap-2">
            {p.name} <Badge color={taskColor[p.task_type]}>{p.task_type}</Badge>
            {p.multi_label && <Badge>multi-label</Badge>}
          </span>
        }
        subtitle={p.description || `Created ${formatDate(p.created_at)}`}
        actions={
          <Link to={`/training/new?project=${p.id}`}>
            <Button variant="primary">
              <Sparkles className="h-4 w-4" /> Train a model
            </Button>
          </Link>
        }
      />
      <Tabs<Tab>
        value={tab}
        onChange={setTab}
        tabs={[
          { id: "datasets", label: "Datasets" },
          { id: "classes", label: p.task_type === "anomaly" ? "Defect categories" : "Classes" },
          { id: "training", label: "Training history" },
          { id: "models", label: "Models" },
          { id: "settings", label: "Settings" },
        ]}
      />
      {tab === "datasets" && <DatasetsTab projectId={p.id} />}
      {tab === "classes" && (
        <Card title={p.task_type === "anomaly" ? "Defect categories" : "Classes"} className="max-w-xl">
          {p.task_type === "segmentation" && <p className="mb-2 text-xs text-slate-500">The class index is the mask pixel value (0 = background).</p>}
          {p.task_type === "anomaly" && <p className="mb-2 text-xs text-slate-500">Optional categories assigned to anomalous images (e.g. scratch, dent).</p>}
          {classes.data ? <ClassManager projectId={p.id} classes={classes.data} noun={noun} /> : <Spinner />}
        </Card>
      )}
      {tab === "training" && <TrainingTab projectId={p.id} />}
      {tab === "models" && <ModelsTab projectId={p.id} />}
      {tab === "settings" && <SettingsTab projectId={p.id} />}
    </div>
  );
}

function DatasetsTab({ projectId }: { projectId: string }) {
  const qc = useQueryClient();
  const datasets = useQuery({ queryKey: qk.datasets(projectId), queryFn: () => api.datasets.list(projectId) });
  const [open, setOpen] = useState(false);
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const create = useMutation({
    mutationFn: () => api.datasets.create({ project_id: projectId, name: name.trim(), description }),
    onSuccess: () => {
      setOpen(false);
      setName("");
      setDescription("");
      qc.invalidateQueries({ queryKey: qk.datasets(projectId) });
      qc.invalidateQueries({ queryKey: qk.project(projectId) });
    },
  });

  return (
    <div>
      <div className="mb-3 flex justify-end">
        <Button variant="primary" onClick={() => setOpen(true)}>
          <Plus className="h-4 w-4" /> New dataset
        </Button>
      </div>
      {datasets.isLoading && <Spinner />}
      {datasets.isError && <ErrorState error={datasets.error} />}
      {datasets.data?.length === 0 && <EmptyState title="No datasets" description="Create a dataset, then upload images, folders or ZIP archives." />}
      <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
        {datasets.data?.map((d) => {
          const total = d.stats?.total ?? d.item_count;
          const annotated = d.stats?.annotated ?? 0;
          return (
            <Link key={d.id} to={`/datasets/${d.id}`} className="rounded-lg border border-slate-200 bg-white p-4 shadow-sm hover:border-indigo-300">
              <div className="flex items-center gap-2 font-semibold text-slate-900">
                <Database className="h-4 w-4 text-slate-400" /> {d.name}
              </div>
              {d.description && <div className="mt-1 text-sm text-slate-500">{d.description}</div>}
              <div className="mt-3 text-xs text-slate-600">
                {total} images · {annotated} annotated
              </div>
              <ProgressBar className="mt-1" value={total ? (100 * annotated) / total : 0} />
              <div className="mt-2 text-xs text-slate-400">
                {d.latest_version ? `latest version v${d.latest_version.version}` : "no versions yet"}
              </div>
            </Link>
          );
        })}
      </div>
      <Modal
        open={open}
        onClose={() => setOpen(false)}
        title="New dataset"
        footer={
          <>
            <Button onClick={() => setOpen(false)}>Cancel</Button>
            <Button variant="primary" disabled={!name.trim()} loading={create.isPending} onClick={() => create.mutate()}>
              Create
            </Button>
          </>
        }
      >
        <div className="space-y-3">
          <Field label="Name">
            <Input value={name} onChange={(e) => setName(e.target.value)} autoFocus />
          </Field>
          <Field label="Description">
            <Input value={description} onChange={(e) => setDescription(e.target.value)} />
          </Field>
        </div>
      </Modal>
    </div>
  );
}

function TrainingTab({ projectId }: { projectId: string }) {
  const jobs = useQuery({ queryKey: qk.jobs({ project_id: projectId }), queryFn: () => api.training.list({ project_id: projectId }), refetchInterval: 5000 });
  if (jobs.isLoading) return <Spinner />;
  if (jobs.isError) return <ErrorState error={jobs.error} />;
  return (
    <Card>
      <JobsTable jobs={jobs.data ?? []} />
    </Card>
  );
}

function ModelsTab({ projectId }: { projectId: string }) {
  const models = useQuery({ queryKey: qk.models({ project_id: projectId }), queryFn: () => api.models.list({ project_id: projectId }) });
  if (models.isLoading) return <Spinner />;
  if (models.isError) return <ErrorState error={models.error} />;
  return (
    <Card>
      <ModelsTable models={models.data ?? []} />
    </Card>
  );
}

function SettingsTab({ projectId }: { projectId: string }) {
  const qc = useQueryClient();
  const navigate = useNavigate();
  const project = useQuery({ queryKey: qk.project(projectId), queryFn: () => api.projects.get(projectId) });
  const [name, setName] = useState(project.data?.name ?? "");
  const [description, setDescription] = useState(project.data?.description ?? "");
  const [multi, setMulti] = useState(project.data?.multi_label ?? false);
  const [confirm, setConfirm] = useState(false);
  const save = useMutation({
    mutationFn: () => api.projects.update(projectId, { name, description, multi_label: multi }),
    onSuccess: () => {
      toast.success("Project saved");
      qc.invalidateQueries({ queryKey: qk.project(projectId) });
      qc.invalidateQueries({ queryKey: qk.projects });
    },
  });
  const remove = useMutation({
    mutationFn: () => api.projects.remove(projectId),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: qk.projects });
      navigate("/projects");
    },
  });
  return (
    <div className="grid max-w-xl gap-4">
      <Card title="Metadata">
        <div className="space-y-3">
          <Field label="Name">
            <Input value={name} onChange={(e) => setName(e.target.value)} />
          </Field>
          <Field label="Description">
            <Input value={description} onChange={(e) => setDescription(e.target.value)} />
          </Field>
          {project.data?.task_type === "classification" && <Toggle checked={multi} onChange={setMulti} label="Multi-label" />}
          <Button variant="primary" loading={save.isPending} onClick={() => save.mutate()}>
            Save
          </Button>
        </div>
      </Card>
      <Card title="Danger zone">
        <Button variant="danger" onClick={() => setConfirm(true)}>
          <Trash2 className="h-4 w-4" /> Delete project
        </Button>
      </Card>
      <ConfirmDialog
        open={confirm}
        danger
        title="Delete project"
        message="This permanently deletes all datasets, annotations, jobs, models and artifacts of this project."
        confirmLabel="Delete"
        loading={remove.isPending}
        onConfirm={() => remove.mutate()}
        onClose={() => setConfirm(false)}
      />
    </div>
  );
}
