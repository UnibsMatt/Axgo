import { fireEvent, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { annotation, dataset, item, mockApi, project, renderWithProviders, stats } from "@/test/utils";
import type { Dataset, Project } from "@/types/api";
import { ClassificationAnnotator } from "./classification/ClassificationAnnotator";
import { AnomalyAnnotator } from "./anomaly/AnomalyAnnotator";

vi.mock("./anomaly/maskUtils", async (orig) => {
  const actual = await orig<typeof import("./anomaly/maskUtils")>();
  return {
    ...actual,
    loadImage: vi.fn(async () => ({}) as HTMLImageElement),
    loadMaskInto: vi.fn(async () => {}),
    isMaskEmpty: vi.fn(() => false),
    exportMaskPng: vi.fn(async () => new Blob([new Uint8Array([137, 80, 78, 71])], { type: "image/png" })),
  };
});

const classes = [
  { id: "c-ok", project_id: "p1", name: "ok", color: "#22c55e", index: 0, description: "" },
  { id: "c-ng", project_id: "p1", name: "defect", color: "#ef4444", index: 1, description: "" },
];

describe("Classification annotation", () => {
  it("assigns the class bound to key 1 to the focused image and autosaves", async () => {
    const api = mockApi({
      "GET /projects/p1/classes": classes,
      "GET /datasets/d1/stats": stats(),
      "GET /datasets/d1/images": { items: [item("i1"), item("i2")], total: 2, offset: 0, limit: 120 },
      "POST /annotations": (c) => annotation("i1", { labels: (c.body as { labels: string[] }).labels }),
      "POST /annotations/bulk": { updated: 2 },
    });
    renderWithProviders(<ClassificationAnnotator dataset={dataset() as Dataset} project={project() as Project} back={null} />);

    expect(await screen.findByTestId("grid-item-i1")).toBeInTheDocument();
    await screen.findByLabelText("Rename defect");
    fireEvent.keyDown(window, { key: "1" });

    await waitFor(() => expect(api.find("POST", "/annotations")).toHaveLength(1));
    expect(api.find("POST", "/annotations")[0].body).toEqual({ item_id: "i1", labels: ["c-ok"] });

    // bulk: select both images (Ctrl/Cmd+A) and press 2
    fireEvent.keyDown(window, { key: "a", ctrlKey: true });
    fireEvent.keyDown(window, { key: "2" });
    await waitFor(() => expect(api.find("POST", "/annotations/bulk")).toHaveLength(1));
    expect(api.find("POST", "/annotations/bulk")[0].body).toEqual({ item_ids: ["i1", "i2"], labels: ["c-ng"], mode: "set" });
  });
});

describe("Anomaly annotation", () => {
  it("marks the image anomalous with the A shortcut and saves the mask", async () => {
    const api = mockApi({
      "GET /projects/p1/classes": [],
      "GET /datasets/d1/stats": stats(),
      "GET /datasets/d1/images": { items: [item("i1")], total: 1, offset: 0, limit: 100 },
      "POST /annotations": (c) => annotation("i1", c.body as Record<string, unknown>),
      "PUT /annotations/i1/mask": annotation("i1", { anomaly_label: "anomalous", has_mask: true, mask_url: "/api/v1/annotations/i1/mask?rev=1", mask_revision: 1 }),
    });
    renderWithProviders(<AnomalyAnnotator dataset={dataset() as Dataset} project={project({ task_type: "anomaly" }) as Project} back={null} />);

    expect(await screen.findByTestId("anomaly-item-i1")).toBeInTheDocument();
    await screen.findByTestId("mask-canvas");
    fireEvent.keyDown(window, { key: "a" });

    await waitFor(() => expect(api.find("POST", "/annotations")).toHaveLength(1));
    expect(api.find("POST", "/annotations")[0].body).toEqual({ item_id: "i1", anomaly_label: "anomalous", status: "annotated" });

    await userEvent.click(screen.getByRole("button", { name: /save mask/i }));
    await waitFor(() => expect(api.find("PUT", "/annotations/i1/mask")).toHaveLength(1));
    const form = api.find("PUT", "/annotations/i1/mask")[0].body as FormData;
    expect(form).toBeInstanceOf(FormData);
    expect(form.get("file")).toBeInstanceOf(Blob);
    expect(await screen.findByText("Mask saved")).toBeInTheDocument();
  });
});
