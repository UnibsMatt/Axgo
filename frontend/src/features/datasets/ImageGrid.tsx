import type React from "react";
import clsx from "clsx";
import type { ReactNode } from "react";
import { apiUrl } from "@/services/api";
import type { DatasetItem } from "@/types/api";

export function ImageGrid({
  items,
  selected,
  focusedId,
  onItemClick,
  onItemDoubleClick,
  renderBadges,
  size = 140,
}: {
  items: DatasetItem[];
  selected?: Set<string>;
  focusedId?: string | null;
  onItemClick?: (item: DatasetItem, e: React.MouseEvent) => void;
  onItemDoubleClick?: (item: DatasetItem) => void;
  renderBadges?: (item: DatasetItem) => ReactNode;
  size?: number;
}) {
  return (
    <div className="grid gap-2" style={{ gridTemplateColumns: `repeat(auto-fill, minmax(${size}px, 1fr))` }} data-testid="image-grid">
      {items.map((item) => {
        const isSel = selected?.has(item.id);
        return (
          <button
            key={item.id}
            type="button"
            data-testid={`grid-item-${item.id}`}
            aria-pressed={isSel}
            onClick={(e) => onItemClick?.(item, e)}
            onDoubleClick={() => onItemDoubleClick?.(item)}
            className={clsx(
              "group relative overflow-hidden rounded-md border-2 bg-slate-100 text-left",
              isSel ? "border-indigo-500 ring-2 ring-indigo-200" : "border-transparent hover:border-slate-300",
              focusedId === item.id && "outline outline-2 outline-offset-1 outline-amber-400",
            )}
          >
            <img src={apiUrl(item.thumbnail_url)} alt={item.original_name} loading="lazy" className="aspect-square w-full object-cover" />
            <div className="absolute left-1 top-1 flex flex-wrap gap-1">{renderBadges?.(item)}</div>
            <div className="truncate bg-white/90 px-1.5 py-0.5 text-[11px] text-slate-600">{item.original_name}</div>
          </button>
        );
      })}
    </div>
  );
}
