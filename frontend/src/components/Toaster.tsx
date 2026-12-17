import clsx from "clsx";
import { X } from "lucide-react";
import { useToasts } from "@/stores/toast";

export function Toaster() {
  const { toasts, dismiss } = useToasts();
  return (
    <div className="pointer-events-none fixed bottom-4 right-4 z-50 flex w-96 flex-col gap-2" aria-live="polite">
      {toasts.map((t) => (
        <div
          key={t.id}
          className={clsx(
            "pointer-events-auto flex items-start gap-2 rounded-md border px-3 py-2 text-sm shadow-lg",
            t.kind === "error" && "border-rose-200 bg-rose-50 text-rose-900",
            t.kind === "success" && "border-emerald-200 bg-emerald-50 text-emerald-900",
            t.kind === "warning" && "border-amber-200 bg-amber-50 text-amber-900",
            t.kind === "info" && "border-slate-200 bg-white text-slate-800",
          )}
        >
          <div className="flex-1 break-words">{t.message}</div>
          <button onClick={() => dismiss(t.id)} aria-label="Dismiss" className="opacity-60 hover:opacity-100">
            <X className="h-4 w-4" />
          </button>
        </div>
      ))}
    </div>
  );
}
