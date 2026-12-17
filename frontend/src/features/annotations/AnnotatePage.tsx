import { useQuery } from "@tanstack/react-query";
import { Link, useParams } from "react-router-dom";
import { ErrorState, Notice, PageHeader, Spinner } from "@/components/ui";
import { api } from "@/services/api";
import { qk } from "@/services/queryKeys";
import { ClassificationAnnotator } from "./classification/ClassificationAnnotator";
import { AnomalyAnnotator } from "./anomaly/AnomalyAnnotator";

/** Picks the annotation tool from the project's task type. */
export function AnnotatePage() {
  const { datasetId = "" } = useParams();
  const dataset = useQuery({ queryKey: qk.dataset(datasetId), queryFn: () => api.datasets.get(datasetId) });
  const projectId = dataset.data?.project_id ?? "";
  const project = useQuery({ queryKey: qk.project(projectId), queryFn: () => api.projects.get(projectId), enabled: !!projectId });

  if (dataset.isError) return <ErrorState error={dataset.error} />;
  if (project.isError) return <ErrorState error={project.error} />;
  if (!dataset.data || !project.data) return <Spinner />;
  const d = dataset.data;
  const p = project.data;

  const back = (
    <Link className="text-sm text-indigo-600" to={`/datasets/${d.id}`}>
      ← {d.name}
    </Link>
  );

  if (p.task_type === "classification") return <ClassificationAnnotator dataset={d} project={p} back={back} />;
  if (p.task_type === "anomaly") return <AnomalyAnnotator dataset={d} project={p} back={back} />;
  return (
    <div>
      <PageHeader title={`Annotate · ${d.name}`} subtitle={back} />
      <Notice tone="planned">
        <b>Segmentation annotation — planned (Phase 6).</b> Import image/mask pairs from the dataset's “Upload / import” tab
        (format <code>segmentation_pairs</code>: <code>images/</code> + <code>masks/</code> with matching file names, pixel value = class index).
        Datasets, versions and segmentation training already work.
      </Notice>
    </div>
  );
}
