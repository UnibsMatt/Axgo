import { fireEvent, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { mockApi, renderWithProviders } from "@/test/utils";
import { UploadPanel } from "./UploadPanel";

class FakeXHR {
  static last: FakeXHR | null = null;
  method = "";
  url = "";
  headers: Record<string, string> = {};
  body: FormData | null = null;
  status = 0;
  responseText = "";
  upload = { onprogress: null as ((e: ProgressEvent) => void) | null };
  onload: (() => void) | null = null;
  onerror: (() => void) | null = null;
  open(method: string, url: string) {
    this.method = method;
    this.url = url;
  }
  setRequestHeader(k: string, v: string) {
    this.headers[k] = v;
  }
  send(body: FormData) {
    this.body = body;
    FakeXHR.last = this;
    setTimeout(() => {
      this.status = 200;
      this.responseText = JSON.stringify({ added: 2, duplicates: 0, skipped: [{ name: "notes.txt", reason: "not an image" }], labels_created: ["cat"], annotations_imported: 2 });
      this.onload?.();
    }, 0);
  }
}

describe("Dataset upload", () => {
  it("sends files as multipart FormData with import format and shows the report", async () => {
    mockApi({});
    vi.stubGlobal("XMLHttpRequest", FakeXHR);
    renderWithProviders(<UploadPanel datasetId="d1" projectId="p1" taskType="classification" />);

    const a = new File([new Uint8Array([1, 2, 3])], "a.png", { type: "image/png" });
    const b = new File([new Uint8Array([4, 5])], "b.jpg", { type: "image/jpeg" });
    fireEvent.change(screen.getByTestId("upload-images"), { target: { files: [a, b] } });
    fireEvent.change(screen.getByLabelText("Import format"), { target: { value: "imagefolder" } });
    expect(screen.getByText(/2 file\(s\) selected/)).toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: /upload 2 file/i }));

    await waitFor(() => expect(FakeXHR.last).not.toBeNull());
    const xhr = FakeXHR.last!;
    expect(xhr.method).toBe("POST");
    expect(xhr.url).toBe("/api/v1/datasets/d1/upload");
    expect(xhr.body).toBeInstanceOf(FormData);
    const files = xhr.body!.getAll("files") as File[];
    expect(files.map((f) => f.name)).toEqual(["a.png", "b.jpg"]);
    expect(xhr.body!.get("import_format")).toBe("imagefolder");

    const report = await screen.findByTestId("upload-report");
    expect(report).toHaveTextContent("Added 2");
    expect(report).toHaveTextContent("new classes: cat");
    expect(report).toHaveTextContent("notes.txt");
  });
});
