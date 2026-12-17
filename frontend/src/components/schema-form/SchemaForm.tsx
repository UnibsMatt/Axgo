import clsx from "clsx";
import { ChevronDown, ChevronRight } from "lucide-react";
import { useMemo, useState, type ReactNode } from "react";
import type { JsonSchema } from "@/types/api";
import { inputCls, Toggle } from "@/components/ui";
import { enumOptions, fieldTitle, getAt, resolveSchema, schemaType, setAt, type Errors, type Values } from "./schema";

interface SchemaFormProps {
  schema: JsonSchema;
  value: Values;
  onChange: (v: Values) => void;
  errors?: Errors;
  disabled?: boolean;
}

/**
 * Generic form generated from a JSON Schema (pydantic v2). Top-level properties are grouped by
 * `ui_group`; nested objects render as collapsible sections. No model-specific code.
 */
export function SchemaForm({ schema, value, onChange, errors = {}, disabled }: SchemaFormProps) {
  const root = schema;
  const resolved = useMemo(() => resolveSchema(schema, root), [schema, root]);
  const groups = useMemo(() => {
    const out = new Map<string, [string, JsonSchema][]>();
    for (const [name, child] of Object.entries(resolved.properties ?? {})) {
      const r = resolveSchema(child, root);
      const group = (child.ui_group as string | undefined) ?? (r.ui_group as string | undefined) ?? "General";
      if (!out.has(group)) out.set(group, []);
      out.get(group)!.push([name, child]);
    }
    return [...out.entries()];
  }, [resolved, root]);

  if (!resolved.properties || Object.keys(resolved.properties).length === 0) {
    return <div className="text-sm text-slate-500">This model has no configurable parameters.</div>;
  }

  const update = (path: string[], v: unknown) => onChange(setAt(value, path, v));

  return (
    <div className="space-y-4" data-testid="schema-form">
      {groups.map(([group, fields]) => (
        <fieldset key={group} className="rounded-md border border-slate-200 p-3">
          <legend className="px-1 text-xs font-semibold uppercase tracking-wide text-slate-500">{group}</legend>
          <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
            {fields.map(([name, child]) => (
              <SchemaField
                key={name}
                name={name}
                path={[name]}
                schema={child}
                root={root}
                value={getAt(value, [name])}
                onChange={update}
                errors={errors}
                disabled={disabled}
                required={resolved.required?.includes(name)}
              />
            ))}
          </div>
        </fieldset>
      ))}
    </div>
  );
}

interface FieldProps {
  name: string;
  path: string[];
  schema: JsonSchema;
  root: JsonSchema;
  value: unknown;
  onChange: (path: string[], v: unknown) => void;
  errors: Errors;
  disabled?: boolean;
  required?: boolean;
}

function SchemaField({ name, path, schema, root, value, onChange, errors, disabled, required }: FieldProps) {
  const s = resolveSchema(schema, root);
  const type = schemaType(s);
  const title = fieldTitle(name, s);
  const id = `sf-${path.join("-")}`;
  const error = errors[path.join(".")];
  const desc = s.description;

  if (type === "object" && s.properties) {
    return <ObjectSection title={title} description={desc} path={path} schema={s} root={root} value={value} onChange={onChange} errors={errors} disabled={disabled} />;
  }

  const label = (
    <label htmlFor={id} className="mb-1 block text-sm font-medium text-slate-700">
      {title}
      {required && <span className="text-rose-500"> *</span>}
    </label>
  );
  const help = error ? (
    <p className="mt-1 text-xs text-rose-600" role="alert">
      {error}
    </p>
  ) : desc ? (
    <p className="mt-1 text-xs text-slate-500">{desc}</p>
  ) : null;
  const invalid = error ? "border-rose-400 focus:border-rose-500 focus:ring-rose-500" : "";

  switch (type) {
    case "boolean":
      return (
        <div>
          <Toggle checked={Boolean(value)} onChange={(v) => onChange(path, v)} label={title} disabled={disabled} />
          {help}
        </div>
      );
    case "enum": {
      const opts = enumOptions(s);
      return (
        <div>
          {label}
          <select
            id={id}
            className={clsx(inputCls, invalid)}
            value={value === undefined || value === null ? "" : String(value)}
            disabled={disabled}
            onChange={(e) => {
              const raw = e.target.value;
              const match = opts.find((o) => String(o) === raw);
              onChange(path, raw === "" && s.nullable ? null : match);
            }}
          >
            {(value === undefined || s.nullable) && <option value="">{s.nullable ? "— none —" : "Select…"}</option>}
            {opts.map((o) => (
              <option key={String(o)} value={String(o)}>
                {String(o)}
              </option>
            ))}
          </select>
          {help}
        </div>
      );
    }
    case "integer":
    case "number": {
      const bounds = [
        s.minimum !== undefined ? `≥ ${s.minimum}` : s.exclusiveMinimum !== undefined ? `> ${s.exclusiveMinimum}` : null,
        s.maximum !== undefined ? `≤ ${s.maximum}` : s.exclusiveMaximum !== undefined ? `< ${s.exclusiveMaximum}` : null,
      ].filter(Boolean);
      return (
        <div>
          {label}
          <input
            id={id}
            type="number"
            className={clsx(inputCls, invalid)}
            disabled={disabled}
            step={type === "integer" ? 1 : "any"}
            min={s.minimum}
            max={s.maximum}
            value={typeof value === "number" ? value : value === undefined || value === null ? "" : String(value)}
            onChange={(e) => {
              const raw = e.target.value;
              if (raw === "") onChange(path, s.nullable ? null : undefined);
              else {
                const n = Number(raw);
                onChange(path, Number.isNaN(n) ? raw : n);
              }
            }}
          />
          {help ?? (bounds.length > 0 && <p className="mt-1 text-xs text-slate-400">{bounds.join(", ")}</p>)}
        </div>
      );
    }
    case "array": {
      const items = s.items ? resolveSchema(s.items, root) : undefined;
      const itemType = items ? schemaType(items) : "string";
      if (itemType === "string" || itemType === "number" || itemType === "integer") {
        const text = Array.isArray(value) ? value.join(", ") : "";
        return (
          <div>
            {label}
            <input
              id={id}
              className={clsx(inputCls, invalid)}
              disabled={disabled}
              defaultValue={text}
              placeholder="comma-separated"
              onBlur={(e) => {
                const parts = e.target.value
                  .split(",")
                  .map((p) => p.trim())
                  .filter(Boolean);
                onChange(path, itemType === "string" ? parts : parts.map(Number));
              }}
            />
            {help}
          </div>
        );
      }
      return <JsonField id={id} label={label} help={help} value={value} onChange={(v) => onChange(path, v)} disabled={disabled} />;
    }
    case "string":
      return (
        <div>
          {label}
          <input
            id={id}
            className={clsx(inputCls, invalid)}
            disabled={disabled}
            value={typeof value === "string" ? value : ""}
            onChange={(e) => onChange(path, e.target.value === "" && s.nullable ? null : e.target.value)}
          />
          {help}
        </div>
      );
    default:
      return <JsonField id={id} label={label} help={help} value={value} onChange={(v) => onChange(path, v)} disabled={disabled} />;
  }
}

function JsonField({ id, label, help, value, onChange, disabled }: { id: string; label: ReactNode; help: ReactNode; value: unknown; onChange: (v: unknown) => void; disabled?: boolean }) {
  const [text, setText] = useState(() => JSON.stringify(value ?? null, null, 2));
  const [bad, setBad] = useState(false);
  return (
    <div className="md:col-span-2">
      {label}
      <textarea
        id={id}
        className={clsx(inputCls, "font-mono text-xs", bad && "border-rose-400")}
        rows={4}
        disabled={disabled}
        value={text}
        onChange={(e) => {
          setText(e.target.value);
          try {
            onChange(JSON.parse(e.target.value));
            setBad(false);
          } catch {
            setBad(true);
          }
        }}
      />
      {bad ? <p className="mt-1 text-xs text-rose-600">Invalid JSON</p> : help}
    </div>
  );
}

function ObjectSection({ title, description, path, schema, root, value, onChange, errors, disabled }: { title: string; description?: string; path: string[]; schema: JsonSchema; root: JsonSchema; value: unknown; onChange: (path: string[], v: unknown) => void; errors: Errors; disabled?: boolean }) {
  const prefix = path.join(".") + ".";
  const hasError = Object.keys(errors).some((k) => k.startsWith(prefix));
  const [open, setOpen] = useState(true);
  return (
    <div className={clsx("rounded-md border md:col-span-2", hasError ? "border-rose-300" : "border-slate-200")}>
      <button type="button" className="flex w-full items-center gap-1 px-3 py-2 text-left text-sm font-medium text-slate-700" onClick={() => setOpen(!open)} aria-expanded={open}>
        {open ? <ChevronDown className="h-4 w-4" /> : <ChevronRight className="h-4 w-4" />}
        {title}
        {description && <span className="ml-2 text-xs font-normal text-slate-500">{description}</span>}
      </button>
      {open && (
        <div className="grid grid-cols-1 gap-3 border-t border-slate-100 p-3 md:grid-cols-2">
          {Object.entries(schema.properties ?? {}).map(([name, child]) => (
            <SchemaField
              key={name}
              name={name}
              path={[...path, name]}
              schema={child}
              root={root}
              value={getAt(value, [name])}
              onChange={onChange}
              errors={errors}
              disabled={disabled}
              required={schema.required?.includes(name)}
            />
          ))}
        </div>
      )}
    </div>
  );
}
