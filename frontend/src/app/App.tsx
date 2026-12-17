import { Navigate, Route, Routes } from "react-router-dom";
import { Layout } from "@/app/Layout";
import { OverviewPage } from "@/features/dashboard/OverviewPage";
import { ProjectsPage } from "@/features/projects/ProjectsPage";
import { ProjectDetailPage } from "@/features/projects/ProjectDetailPage";
import { DatasetPage } from "@/features/datasets/DatasetPage";
import { AnnotatePage } from "@/features/annotations/AnnotatePage";
import { TrainingWizard } from "@/features/training/TrainingWizard";
import { JobsPage } from "@/features/monitoring/JobsPage";
import { JobPage } from "@/features/monitoring/JobPage";
import { ModelsPage } from "@/features/models/ModelsPage";
import { ModelDetailPage } from "@/features/models/ModelDetailPage";
import { ComparePage } from "@/features/models/ComparePage";
import { ExportCenterPage } from "@/features/exports/ExportCenterPage";
import { HardwarePage } from "@/features/hardware/HardwarePage";
import { SettingsPage } from "@/features/hardware/SettingsPage";
import { Toaster } from "@/components/Toaster";

export function App() {
  return (
    <>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<OverviewPage />} />
          <Route path="projects" element={<ProjectsPage />} />
          <Route path="projects/:projectId" element={<ProjectDetailPage />} />
          <Route path="datasets/:datasetId" element={<DatasetPage />} />
          <Route path="datasets/:datasetId/annotate" element={<AnnotatePage />} />
          <Route path="training/new" element={<TrainingWizard />} />
          <Route path="jobs" element={<JobsPage />} />
          <Route path="jobs/:jobId" element={<JobPage />} />
          <Route path="models" element={<ModelsPage />} />
          <Route path="models/compare" element={<ComparePage />} />
          <Route path="models/:modelId" element={<ModelDetailPage />} />
          <Route path="exports" element={<ExportCenterPage />} />
          <Route path="hardware" element={<HardwarePage />} />
          <Route path="settings" element={<SettingsPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Route>
      </Routes>
      <Toaster />
    </>
  );
}
