import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { describe, expect, it } from "vitest";
import { SchemaForm } from "./SchemaForm";
import { initialValues, validate, type Values } from "./schema";
import { sampleSchema } from "@/test/fixtures";

function Harness({ onValue }: { onValue?: (v: Values) => void }) {
  const [value, setValue] = useState<Values>(() => initialValues(sampleSchema, { optimizer: "sgd" }));
  const errors = validate(sampleSchema, value);
  return (
    <SchemaForm
      schema={sampleSchema}
      value={value}
      errors={errors}
      onChange={(v) => {
        setValue(v);
        onValue?.(v);
      }}
    />
  );
}

describe("SchemaForm", () => {
  it("computes defaults including nested $ref objects and overrides", () => {
    expect(initialValues(sampleSchema, { optimizer: "sgd" })).toEqual({
      image_size: 224,
      learning_rate: 0.001,
      optimizer: "sgd",
      backbone: null,
      augmentation: { horizontal_flip: true, rotation_degrees: 0 },
    });
  });

  it("renders groups, enums, toggles and nested sections from the schema", () => {
    render(<Harness />);
    for (const group of ["Data", "Optimization", "Augmentation", "General"]) expect(screen.getByText(group)).toBeInTheDocument();
    const optimizer = screen.getByLabelText("Optimizer") as HTMLSelectElement;
    expect([...optimizer.options].map((o) => o.value)).toEqual(["adamw", "adam", "sgd"]);
    expect(optimizer.value).toBe("sgd");
    expect(screen.getByRole("button", { name: /augmentationconfig/i })).toBeInTheDocument();
    expect(screen.getByRole("switch", { name: "Horizontal flip" })).toBeInTheDocument();
    expect(screen.getByText("Horizontal flip")).toBeInTheDocument();
    expect(screen.getByLabelText("Random rotation (°)")).toHaveValue(0);
  });

  it("validates bounds, exclusiveMinimum and integers", async () => {
    let latest: Values = {};
    render(<Harness onValue={(v) => (latest = v)} />);
    const size = screen.getByLabelText(/image size/i);
    fireEvent.change(size, { target: { value: "16" } });
    expect(await screen.findByText("Must be ≥ 32")).toBeInTheDocument();
    fireEvent.change(size, { target: { value: "64.5" } });
    expect(await screen.findByText("Must be an integer")).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Learning Rate"), { target: { value: "0" } });
    expect(await screen.findByText("Must be > 0")).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Random rotation (°)"), { target: { value: "200" } });
    expect(await screen.findByText("Must be ≤ 180")).toBeInTheDocument();
    expect(latest.augmentation).toEqual({ horizontal_flip: true, rotation_degrees: 200 });

    await userEvent.click(screen.getByRole("switch"));
    expect((latest.augmentation as Values).horizontal_flip).toBe(false);
  });

  it("returns no errors for valid values", () => {
    expect(validate(sampleSchema, initialValues(sampleSchema))).toEqual({});
    expect(validate(sampleSchema, { ...initialValues(sampleSchema), optimizer: "rmsprop" })).toEqual({ optimizer: "Must be one of adamw, adam, sgd" });
  });
});
