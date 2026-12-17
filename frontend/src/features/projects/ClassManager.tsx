import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Check, Pencil, Plus, Trash2, X } from "lucide-react";
import { useState } from "react";
import { Button, ConfirmDialog, Input } from "@/components/ui";
import { api } from "@/services/api";
import { qk } from "@/services/queryKeys";
import type { LabelClass } from "@/types/api";

const DEFAULT_COLORS = ["#ef4444", "#22c55e", "#3b82f6", "#f59e0b", "#a855f7", "#06b6d4", "#ec4899", "#84cc16", "#f97316"];

export function ClassManager({ projectId, classes, compact, noun = "class" }: { projectId: string; classes: LabelClass[]; compact?: boolean; noun?: string }) {
  const qc = useQueryClient();
  const [name, setName] = useState("");
  const [editing, setEditing] = useState<string | null>(null);
  const [editName, setEditName] = useState("");
  const [toDelete, setToDelete] = useState<LabelClass | null>(null);
  const invalidate = () => {
    qc.invalidateQueries({ queryKey: qk.classes(projectId) });
    qc.invalidateQueries({ queryKey: qk.project(projectId) });
  };

  const create = useMutation({
    mutationFn: () => api.projects.createClass(projectId, { name: name.trim(), color: DEFAULT_COLORS[classes.length % DEFAULT_COLORS.length] }),
    onSuccess: () => {
      setName("");
      invalidate();
    },
  });
  const update = useMutation({
    mutationFn: (v: { id: string; name?: string; color?: string }) => api.classes.update(v.id, { name: v.name, color: v.color }),
    onSuccess: () => {
      setEditing(null);
      invalidate();
    },
  });
  const remove = useMutation({
    mutationFn: (id: string) => api.classes.remove(id),
    onSuccess: () => {
      setToDelete(null);
      invalidate();
      qc.invalidateQueries({ queryKey: ["dataset"] });
    },
  });

  return (
    <div className="space-y-2">
      <form
        className="flex gap-2"
        onSubmit={(e) => {
          e.preventDefault();
          if (name.trim()) create.mutate();
        }}
      >
        <Input value={name} onChange={(e) => setName(e.target.value)} placeholder={`New ${noun} name`} aria-label={`New ${noun} name`} />
        <Button type="submit" variant="primary" disabled={!name.trim()} loading={create.isPending} size={compact ? "sm" : "md"}>
          <Plus className="h-4 w-4" /> Add
        </Button>
      </form>
      <ul className="divide-y divide-slate-100 rounded-md border border-slate-200">
        {classes.length === 0 && <li className="px-3 py-2 text-sm text-slate-500">No {noun}es yet.</li>}
        {classes.map((c, i) => (
          <li key={c.id} className="flex items-center gap-2 px-3 py-1.5 text-sm">
            <input
              type="color"
              value={c.color}
              aria-label={`Color of ${c.name}`}
              className="h-5 w-6 cursor-pointer border-0 bg-transparent p-0"
              onChange={(e) => update.mutate({ id: c.id, color: e.target.value })}
            />
            {editing === c.id ? (
              <>
                <Input value={editName} onChange={(e) => setEditName(e.target.value)} className="py-0.5" autoFocus />
                <button aria-label="Save" onClick={() => update.mutate({ id: c.id, name: editName.trim() })} className="text-emerald-600">
                  <Check className="h-4 w-4" />
                </button>
                <button aria-label="Cancel" onClick={() => setEditing(null)} className="text-slate-500">
                  <X className="h-4 w-4" />
                </button>
              </>
            ) : (
              <>
                <span className="flex-1 truncate">{c.name}</span>
                {i < 9 && <kbd className="rounded border border-slate-200 bg-slate-50 px-1 text-[10px] text-slate-500">{i + 1}</kbd>}
                <span className="text-xs text-slate-400">#{c.index}</span>
                <button
                  aria-label={`Rename ${c.name}`}
                  onClick={() => {
                    setEditing(c.id);
                    setEditName(c.name);
                  }}
                  className="text-slate-400 hover:text-slate-700"
                >
                  <Pencil className="h-3.5 w-3.5" />
                </button>
                <button aria-label={`Delete ${c.name}`} onClick={() => setToDelete(c)} className="text-slate-400 hover:text-rose-600">
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </>
            )}
          </li>
        ))}
      </ul>
      <ConfirmDialog
        open={!!toDelete}
        title={`Delete ${noun}`}
        danger
        message={`Delete "${toDelete?.name}"? It will be removed from all annotations.`}
        confirmLabel="Delete"
        loading={remove.isPending}
        onConfirm={() => toDelete && remove.mutate(toDelete.id)}
        onClose={() => setToDelete(null)}
      />
    </div>
  );
}
