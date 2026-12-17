import { fireEvent, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { mockApi, project, renderWithProviders } from "@/test/utils";
import { ProjectsPage } from "./ProjectsPage";

describe("Projects", () => {
  it("lists projects and creates a new one", async () => {
    const api = mockApi({
      "GET /projects": [project()],
      "POST /projects": (c) => project({ id: "p2", ...(c.body as Record<string, unknown>) }),
    });
    renderWithProviders(<ProjectsPage />, { route: "/projects", path: "/projects" });

    expect(await screen.findByText("Parts")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: /new project/i }));
    await userEvent.type(screen.getByPlaceholderText(/pcb inspection/i), "Casting defects");
    fireEvent.change(screen.getByLabelText("Project type"), { target: { value: "anomaly" } });
    await userEvent.click(screen.getByRole("button", { name: /create project/i }));

    await waitFor(() => expect(api.find("POST", "/projects")).toHaveLength(1));
    expect(api.find("POST", "/projects")[0].body).toEqual({ name: "Casting defects", description: "", task_type: "anomaly", multi_label: false });
    expect(await screen.findByTestId("navigated")).toBeInTheDocument();
  });

  it("shows the empty state", async () => {
    mockApi({ "GET /projects": [] });
    renderWithProviders(<ProjectsPage />, { route: "/projects", path: "/projects" });
    expect(await screen.findByText(/no projects yet/i)).toBeInTheDocument();
  });
});
