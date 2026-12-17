import { act, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { FakeEventSource, mockApi, renderWithProviders } from "@/test/utils";
import { JobPage } from "./JobPage";
import { groupMetricKeys, toRows } from "./MetricCharts";

const job = (overrides: Record<string, unknown> = {}) => ({
  id: "job1",
  project_id: "p1",
  kind: "train",
  status: "running",
  family: "classification",
  architecture: "resnet18",
  name: "resnet18",
  dataset_version_id: "v1",
  config: { params: {}, hardware: { device: "auto" }, export_formats: ["onnx"] },
  device: "cuda:0",
  worker: "celery@w1",
  progress: { epoch: 1, total_epochs: 10, step: 5, total_steps: 10, percent: 15 },
  latest_metrics: {},
  error: null,
  cancel_requested: false,
  retry_of: null,
  model_id: null,
  created_at: "2026-01-01T00:00:00Z",
  started_at: "2026-01-01T00:00:01Z",
  finished_at: null,
  duration_s: null,
  resources: {},
  ...overrides,
});

describe("Job monitor", () => {
  it("renders SSE metric events, logs and supports cancellation", async () => {
    FakeEventSource.instances = [];
    vi.stubGlobal("EventSource", FakeEventSource);
    const api = mockApi({
      "GET /training/jobs/job1": job(),
      "GET /training/jobs/job1/metrics": { history: [] },
      "GET /training/jobs/job1/checkpoints": [],
      "GET /training/jobs/job1/logs": { lines: ["epoch 1 started"], next_offset: 1 },
      "GET /monitoring/gpu": { timestamp: "", gpus: [{ worker: "celery@w1", index: 0, name: "RTX 3070", utilization_percent: 80, memory_used_mb: 4000, memory_total_mb: 8192, temperature_c: 60 }] },
      "POST /training/jobs/job1/cancel": job({ cancel_requested: true }),
    });
    renderWithProviders(<JobPage />, { route: "/jobs/job1", path: "/jobs/:jobId" });

    expect(await screen.findByText("1 / 10")).toBeInTheDocument();
    expect(await screen.findByText(/epoch 1 started/)).toBeInTheDocument();
    expect(await screen.findByText("RTX 3070", { exact: false })).toBeInTheDocument();
    await waitFor(() => expect(FakeEventSource.instances.length).toBeGreaterThan(0));
    const es = FakeEventSource.instances.at(-1)!;
    expect(es.url).toContain("job_id=job1");

    act(() => {
      es.emit("job.metrics", { job_id: "job1", epoch: 1, step: null, phase: "epoch", values: { train_loss: 0.9, val_loss: 0.8, val_accuracy: 0.61 }, timestamp: "" });
      es.emit("job.metrics", { job_id: "job1", epoch: 2, step: null, phase: "epoch", values: { train_loss: 0.5, val_loss: 0.6, val_accuracy: 0.7734 }, timestamp: "" });
      es.emit("job.log", { job_id: "job1", line: "epoch 2/10 val_accuracy=0.7734", level: "info", timestamp: "" });
      es.emit("job.progress", { job_id: "job1", progress: { epoch: 2, total_epochs: 10, percent: 20 } });
    });

    const latest = await screen.findByTestId("latest-metrics");
    expect(latest).toHaveTextContent("0.7734");
    expect(screen.getByTestId("metric-charts")).toHaveTextContent("Loss");
    expect(screen.getByTestId("metric-charts")).toHaveTextContent("Accuracy / precision / recall / F1");
    expect(screen.getByText("2 / 10")).toBeInTheDocument();
    expect(screen.getByTestId("job-logs")).toHaveTextContent("val_accuracy=0.7734");

    await userEvent.click(screen.getByRole("button", { name: /^cancel$/i }));
    await userEvent.click(screen.getByRole("button", { name: /cancel job/i }));
    await waitFor(() => expect(api.find("POST", "/training/jobs/job1/cancel")).toHaveLength(1));
    expect(api.find("POST", "/training/jobs/job1/cancel")[0].url).toContain("force=false");
    expect((await screen.findAllByText(/cancellation requested/i)).length).toBeGreaterThan(0);
  });

  it("groups metric keys and merges rows by epoch", () => {
    const groups = groupMetricKeys(["train_loss", "val_accuracy", "image_AUROC", "mean_iou", "lr", "foo"]).map((g) => g.id);
    expect(groups).toEqual(["loss", "anomaly", "segmentation", "classification", "lr", "other"]);
    const rows = toRows([
      { epoch: 1, step: null, phase: "train", values: { train_loss: 1 }, timestamp: "" },
      { epoch: 1, step: null, phase: "val", values: { val_loss: 2 }, timestamp: "" },
    ]);
    expect(rows).toEqual([{ x: 1, train_loss: 1, val_loss: 2 }]);
  });
});
