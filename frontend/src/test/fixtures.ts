import type { JsonSchema } from "@/types/api";

// Shape produced by pydantic v2 `model_json_schema()` (nested model via $ref, Literal enum, bounds).
export const sampleSchema: JsonSchema = {
  $defs: {
    AugmentationConfig: {
      properties: {
        horizontal_flip: { default: true, title: "Horizontal flip", type: "boolean" },
        rotation_degrees: { default: 0, maximum: 180, minimum: 0, title: "Random rotation (°)", type: "number" },
      },
      title: "AugmentationConfig",
      type: "object",
    },
  },
  properties: {
    image_size: { default: 224, maximum: 1024, minimum: 32, title: "Image size (px)", type: "integer", ui_group: "Data" },
    learning_rate: { default: 0.001, exclusiveMinimum: 0, maximum: 1, title: "Learning Rate", type: "number", ui_group: "Optimization" },
    optimizer: { default: "adamw", enum: ["adamw", "adam", "sgd"], title: "Optimizer", type: "string", ui_group: "Optimization" },
    backbone: { anyOf: [{ type: "string" }, { type: "null" }], default: null, title: "Backbone" },
    augmentation: { $ref: "#/$defs/AugmentationConfig", ui_group: "Augmentation" },
  },
  title: "ClassificationConfig",
  type: "object",
};

