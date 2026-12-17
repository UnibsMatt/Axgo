// JSON-Schema utilities for pydantic v2 generated schemas: $ref resolution, defaults, validation.
import type { JsonSchema } from "@/types/api";

export type Values = Record<string, unknown>;
export type Errors = Record<string, string>;

function lookupRef(ref: string, root: JsonSchema): JsonSchema | undefined {
  if (!ref.startsWith("#/")) return undefined;
  let node: unknown = root;
  for (const raw of ref.slice(2).split("/")) {
    const part = raw.replace(/~1/g, "/").replace(/~0/g, "~");
    if (node && typeof node === "object" && part in (node as Record<string, unknown>)) {
      node = (node as Record<string, unknown>)[part];
    } else {
      return undefined;
    }
  }
  return node as JsonSchema;
}

/**
 * Resolve `$ref`, single-element `allOf`, and `anyOf/oneOf` with `null` (Optional[...]).
 * Sibling keywords (title, description, default, ui_group...) override the referenced schema.
 */
export function resolveSchema(schema: JsonSchema, root: JsonSchema, depth = 0): JsonSchema & { nullable?: boolean } {
  if (depth > 20) return schema;
  let current: JsonSchema & { nullable?: boolean } = { ...schema };
  if (current.$ref) {
    const target = lookupRef(current.$ref, root);
    const { $ref: _ignored, ...siblings } = current;
    void _ignored;
    if (target) current = { ...resolveSchema(target, root, depth + 1), ...siblings };
  }
  if (current.allOf && current.allOf.length === 1) {
    const { allOf, ...siblings } = current;
    current = { ...resolveSchema(allOf[0], root, depth + 1), ...siblings };
  }
  const union = current.anyOf ?? current.oneOf;
  if (union && union.length > 0) {
    const nonNull = union.filter((s) => s.type !== "null");
    if (nonNull.length === 1 && nonNull.length < union.length) {
      const { anyOf: _a, oneOf: _o, ...siblings } = current;
      void _a;
      void _o;
      current = { ...resolveSchema(nonNull[0], root, depth + 1), ...siblings, nullable: true };
    }
  }
  if (Array.isArray(current.type)) {
    const types = current.type.filter((t) => t !== "null");
    current = { ...current, type: types[0], nullable: current.type.includes("null") || current.nullable };
  }
  return current;
}

export function schemaType(schema: JsonSchema): string {
  if (schema.enum || schema.const !== undefined) return "enum";
  if (typeof schema.type === "string") return schema.type;
  if (schema.properties) return "object";
  return "unknown";
}

export function enumOptions(schema: JsonSchema): unknown[] {
  if (schema.enum) return schema.enum;
  if (schema.const !== undefined) return [schema.const];
  return [];
}

/** Defaults derived from the schema (recursively for nested objects). */
export function schemaDefaults(schema: JsonSchema, root: JsonSchema = schema): unknown {
  const s = resolveSchema(schema, root);
  if (s.default !== undefined) {
    if (schemaType(s) === "object" && s.properties && typeof s.default === "object" && s.default !== null) {
      return { ...(schemaDefaults({ ...s, default: undefined }, root) as Values), ...(s.default as Values) };
    }
    return structuredClone(s.default);
  }
  if (schemaType(s) === "object" && s.properties) {
    const out: Values = {};
    for (const [k, child] of Object.entries(s.properties)) {
      const v = schemaDefaults(child, root);
      if (v !== undefined) out[k] = v;
    }
    return out;
  }
  if (s.const !== undefined) return s.const;
  return undefined;
}

function isPlainObject(v: unknown): v is Values {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

/** Deep merge: `override` wins; nested objects merged. */
export function deepMerge(base: unknown, override: unknown): unknown {
  if (isPlainObject(base) && isPlainObject(override)) {
    const out: Values = { ...base };
    for (const [k, v] of Object.entries(override)) out[k] = deepMerge(base[k], v);
    return out;
  }
  return override === undefined ? base : override;
}

export function initialValues(schema: JsonSchema, defaults?: Values): Values {
  return deepMerge(schemaDefaults(schema) ?? {}, defaults ?? {}) as Values;
}

/** Validate a value tree. Returns a map of dot-path → message. */
export function validate(schema: JsonSchema, value: unknown, root: JsonSchema = schema, path = ""): Errors {
  const s = resolveSchema(schema, root);
  const errors: Errors = {};
  const type = schemaType(s);
  const label = path || "value";

  if (value === undefined || value === null || value === "") {
    if (s.nullable || value === undefined) return errors;
  }

  switch (type) {
    case "object": {
      if (!isPlainObject(value)) {
        errors[path] = "Must be an object";
        break;
      }
      for (const req of s.required ?? []) {
        if (value[req] === undefined || value[req] === "") errors[path ? `${path}.${req}` : req] = "Required";
      }
      for (const [k, child] of Object.entries(s.properties ?? {})) {
        if (value[k] === undefined) continue;
        Object.assign(errors, validate(child, value[k], root, path ? `${path}.${k}` : k));
      }
      break;
    }
    case "integer":
    case "number": {
      if (typeof value !== "number" || Number.isNaN(value)) {
        errors[path] = "Must be a number";
        break;
      }
      if (type === "integer" && !Number.isInteger(value)) errors[path] = "Must be an integer";
      else if (s.minimum !== undefined && value < s.minimum) errors[path] = `Must be ≥ ${s.minimum}`;
      else if (s.maximum !== undefined && value > s.maximum) errors[path] = `Must be ≤ ${s.maximum}`;
      else if (s.exclusiveMinimum !== undefined && value <= s.exclusiveMinimum) errors[path] = `Must be > ${s.exclusiveMinimum}`;
      else if (s.exclusiveMaximum !== undefined && value >= s.exclusiveMaximum) errors[path] = `Must be < ${s.exclusiveMaximum}`;
      break;
    }
    case "boolean":
      if (typeof value !== "boolean") errors[path] = "Must be true or false";
      break;
    case "string": {
      if (typeof value !== "string") {
        errors[path] = "Must be text";
        break;
      }
      if (s.minLength !== undefined && value.length < s.minLength) errors[path] = `At least ${s.minLength} characters`;
      else if (s.maxLength !== undefined && value.length > s.maxLength) errors[path] = `At most ${s.maxLength} characters`;
      else if (s.pattern && !new RegExp(s.pattern).test(value)) errors[path] = `Must match ${s.pattern}`;
      break;
    }
    case "enum": {
      const opts = enumOptions(s);
      if (!opts.some((o) => o === value)) errors[path] = `Must be one of ${opts.join(", ")}`;
      break;
    }
    case "array": {
      if (!Array.isArray(value)) {
        errors[path] = "Must be a list";
        break;
      }
      if (s.items) {
        value.forEach((item, i) => Object.assign(errors, validate(s.items as JsonSchema, item, root, `${path}.${i}`)));
      }
      break;
    }
    default:
      break;
  }
  void label;
  return errors;
}

export function getAt(obj: unknown, path: string[]): unknown {
  let cur = obj;
  for (const p of path) {
    if (!isPlainObject(cur)) return undefined;
    cur = cur[p];
  }
  return cur;
}

export function setAt(obj: Values, path: string[], value: unknown): Values {
  if (path.length === 0) return value as Values;
  const [head, ...rest] = path;
  const child = isPlainObject(obj[head]) ? (obj[head] as Values) : {};
  return { ...obj, [head]: rest.length ? setAt(child, rest, value) : value };
}

export function fieldTitle(name: string, schema: JsonSchema): string {
  if (schema.title) return schema.title;
  return name.replace(/_/g, " ").replace(/^\w/, (c) => c.toUpperCase());
}
