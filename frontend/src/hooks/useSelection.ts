import { useCallback, useRef, useState } from "react";

/**
 * Gallery multi-selection with click / ctrl-cmd-click (toggle) / shift-click (range) semantics.
 * `ids` is the currently visible ordered list.
 */
export function useSelection(ids: string[]) {
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const anchor = useRef<string | null>(null);

  const click = useCallback(
    (id: string, e?: { shiftKey?: boolean; ctrlKey?: boolean; metaKey?: boolean }) => {
      setSelected((prev) => {
        if (e?.shiftKey && anchor.current && ids.includes(anchor.current)) {
          const a = ids.indexOf(anchor.current);
          const b = ids.indexOf(id);
          const [from, to] = a < b ? [a, b] : [b, a];
          const next = new Set(e.ctrlKey || e.metaKey ? prev : []);
          ids.slice(from, to + 1).forEach((x) => next.add(x));
          return next;
        }
        anchor.current = id;
        if (e?.ctrlKey || e?.metaKey) {
          const next = new Set(prev);
          if (next.has(id)) next.delete(id);
          else next.add(id);
          return next;
        }
        return new Set([id]);
      });
    },
    [ids],
  );

  const toggle = useCallback((id: string) => {
    anchor.current = id;
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }, []);

  const selectAll = useCallback(() => setSelected(new Set(ids)), [ids]);
  const clear = useCallback(() => setSelected(new Set()), []);
  const set = useCallback((next: string[]) => setSelected(new Set(next)), []);

  return { selected, click, toggle, selectAll, clear, set, anchor };
}
