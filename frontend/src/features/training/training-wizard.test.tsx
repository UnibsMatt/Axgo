import { fireEvent, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { sampleSchema } from "@/test/fixtures";
import { dataset, mockApi, project, renderWithProviders, stats } from "@/test/utils";
import { TrainingWizard } from "./TrainingWizard";

const descriptor = (name: string, available = true) => ({
  key: `classification/${name}`,
  family: "classification",
  name,
  display_name: name === "resnet18" ? "ResNet-18" : "Tiny CNN",
  framework: "pytorch",
  description: "test model",
  tasks: [],
  tags: [],
  export_formats: ["onnx", "torchscript"],
  default_export_format: "onnx",
  dataset_requirements: { task: "classification", min_images: 4, min_images_per_class: 5, min_classes: 2, requires_masks: false, supports_masks: false, requires_normal_images: false, supports_multi_label: true, notes: "" },
  capabilities: { supports_cpu: true, supports_gpu: true, epoch_based: true, supports_early_stopping: true, supports_pretrained: true, supports_mixed_precision: true, supports_cancellation: true, estimated_vram_mb: 2048, cpu_feasible: true, notes: "" },
  evaluation_metrics: [],
  input_spec: {},
  output_spec: [],
  availability: available ? { available: true, reason: null } : { available: false, reason: "Missing packages: torchvision" },
  config_schema: sampleSchema,
  default_config: { image_size: 128 },
});

describe("Training wizard", () => {
  it("walks from project to review and validates the request", async () => {
    const api = mockApi({
      "GET /projects": [project()],
      "GET /datasets": [dataset()],
      "GET /datasets/d1/versions": [{ id: "v1", dataset_id: "d1", version: 1, note: "", item_count: 20, stats: stats({ annotated: 20 }), created_at: "2026-01-01T00:00:00Z" }],
      "GET /models/registry": [descriptor("resnet18"), descriptor("tiny_cnn", false)],
      "GET /hardware": {
        api: {},
        workers: [],
        summary: { gpu_available: false, gpu_count: 0, device_options: ["auto", "cpu"], message: "No GPU detected" },
      },
      "POST /training/validate": (c) => ({ valid: true, issues: [{ severity: "warning", code: "class_imbalance", message: "Class 'b' has 3 images" }], params: (c.body as { params: object }).params, device: { requested: "auto", resolved_hint: "cpu", message: "Training will run on CPU" } }),
      "POST /training/jobs": { id: "job1" },
    });
    renderWithProviders(<TrainingWizard />, { route: "/training/new?project=p1", path: "/training/new" });

    const next = () => userEvent.click(screen.getByRole("button", { name: "Next" }));
    // 1. project preselected from the query string
    await screen.findByText(/model family/i);
    await next();
    // 2. dataset + version
    fireEvent.change(await screen.findByLabelText("Dataset"), { target: { value: "d1" } });
    await waitFor(() => expect((screen.getByLabelText("Dataset version") as HTMLSelectElement).value).toBe("v1"));
    await next();
    // 3. architecture (unavailable one is disabled)
    expect(await screen.findByTestId("arch-tiny_cnn")).toBeDisabled();
    await userEvent.click(screen.getByTestId("arch-resnet18"));
    await next();
    // 4. parameters generated from the schema, defaults merged
    expect(await screen.findByLabelText(/image size/i)).toHaveValue(128);
    await next();
    // 5. hardware
    expect(await screen.findByText(/training will run on CPU/i)).toBeInTheDocument();
    await next();
    // 6. export formats
    expect(screen.getByText("recommended")).toBeInTheDocument();
    await next();
    // 7. review
    expect(await screen.findByTestId("review-step")).toBeInTheDocument();
    await waitFor(() => expect(api.find("POST", "/training/validate")).toHaveLength(1));
    const body = api.find("POST", "/training/validate")[0].body as Record<string, unknown>;
    expect(body).toMatchObject({ project_id: "p1", dataset_version_id: "v1", family: "classification", architecture: "resnet18", hardware: { device: "auto" }, export_formats: ["onnx"] });
    expect((body.params as Record<string, unknown>).image_size).toBe(128);
    expect(await screen.findByText(/configuration is valid/i)).toBeInTheDocument();
    expect(screen.getByText(/class 'b' has 3 images/i)).toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: /start training/i }));
    await waitFor(() => expect(api.find("POST", "/training/jobs")).toHaveLength(1));
    expect(await screen.findByTestId("navigated")).toBeInTheDocument();
  });
});
