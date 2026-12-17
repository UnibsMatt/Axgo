import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { mockApi, project, renderWithProviders } from "@/test/utils";
import { ConfusionMatrix } from "./ModelDetailPage";
import { ModelsPage } from "./ModelsPage";

const model = (id: string, version: number, overrides: Record<string, unknown> = {}) => ({
  id,
  project_id: "p1",
  job_id: "job1",
  name: "resnet18",
  family: "classification",
  architecture: "resnet18",
  framework: "pytorch",
  version,
  dataset_version_id: "v1",
  config: {},
  metrics: { val_accuracy: 0.9 + version / 100 },
  evaluation: null,
  status: "staged",
  model_meta: { classes: ["ok", "defect"] },
  created_at: "2026-01-01T00:00:00Z",
  artifact_prefix: `projects/p1/models/classification/resnet18/v${version}`,
  supported_export_formats: ["onnx"],
  exports: [],
  ...overrides,
});

describe("Model registry", () => {
  it("lists model versions and promotes one", async () => {
    const api = mockApi({
      "GET /projects": [project()],
      "GET /models": [model("m1", 1), model("m2", 2, { status: "production" })],
      "POST /models/m1/promote": model("m1", 1, { status: "production" }),
    });
    renderWithProviders(<ModelsPage />, { route: "/models", path: "/models" });

    expect(await screen.findByText("v1")).toBeInTheDocument();
    expect(screen.getByText("v2")).toBeInTheDocument();
    expect(screen.getByText("val_accuracy: 0.9100")).toBeInTheDocument();
    // only the staged model offers promotion
    expect(screen.queryByRole("button", { name: /promote resnet18 v2/i })).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: /promote resnet18 v1/i }));
    await waitFor(() => expect(api.find("POST", "/models/m1/promote")).toHaveLength(1));
    expect(await screen.findByText(/promoted to production/i)).toBeInTheDocument();

    // compare requires two selections
    const compare = screen.getByRole("button", { name: /compare/i });
    expect(compare).toBeDisabled();
    await userEvent.click(screen.getByLabelText("Select resnet18 v1"));
    await userEvent.click(screen.getByLabelText("Select resnet18 v2"));
    expect(compare).toBeEnabled();
  });

  it("renders a confusion matrix heatmap", () => {
    render(<ConfusionMatrix matrix={[[5, 1], [2, 7]]} labels={["ok", "defect"]} />);
    const cm = screen.getByTestId("confusion-matrix");
    expect(cm).toHaveTextContent("ok");
    expect(cm).toHaveTextContent("7");
  });
});
