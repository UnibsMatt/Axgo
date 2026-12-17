import clsx from "clsx";
import { Brush, Eraser, Eye, Hand, Maximize, Pentagon, Undo2 } from "lucide-react";
import { forwardRef, useCallback, useEffect, useImperativeHandle, useRef, useState, type PointerEvent as ReactPointerEvent, type ReactNode } from "react";
import { useHotkeys } from "@/hooks/useHotkeys";
import { createCanvas, ctx2d, exportMaskPng, isMaskEmpty, loadImage, loadMaskInto, MASK_RGB } from "./maskUtils";

export type Tool = "brush" | "eraser" | "polygon" | "pan";
export type ViewMode = "overlay" | "image" | "mask";

export interface MaskEditorHandle {
  exportPng: () => Promise<Blob>;
  isEmpty: () => boolean;
  isDirty: () => boolean;
  markSaved: () => void;
  clear: () => void;
}

interface Props {
  imageUrl: string;
  maskUrl: string | null;
  width: number;
  height: number;
  onDirtyChange?: (dirty: boolean) => void;
}

type Pt = { x: number; y: number };
const MAX_UNDO = 15;

export const MaskEditor = forwardRef<MaskEditorHandle, Props>(function MaskEditor({ imageUrl, maskUrl, width, height, onDirtyChange }, ref) {
  const containerRef = useRef<HTMLDivElement>(null);
  const viewRef = useRef<HTMLCanvasElement>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);
  const maskRef = useRef<HTMLCanvasElement>(createCanvas(width, height));
  const view = useRef({ scale: 1, ox: 0, oy: 0 });
  const undo = useRef<ImageData[]>([]);
  const painting = useRef<{ last: Pt } | null>(null);
  const panning = useRef<{ x: number; y: number; ox: number; oy: number } | null>(null);
  const hover = useRef<Pt | null>(null);
  const spaceHeld = useRef(false);
  const dirtyRef = useRef(false);

  const [tool, setTool] = useState<Tool>("brush");
  const [brush, setBrush] = useState(20);
  const [opacity, setOpacity] = useState(0.5);
  const [mode, setMode] = useState<ViewMode>("overlay");
  const [polygon, setPolygon] = useState<Pt[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [zoom, setZoom] = useState(1);
  const [, force] = useState(0);

  const setDirty = useCallback(
    (d: boolean) => {
      if (dirtyRef.current !== d) {
        dirtyRef.current = d;
        onDirtyChange?.(d);
      }
    },
    [onDirtyChange],
  );

  // ------------------------------------------------------------------ rendering
  const redraw = useCallback(() => {
    const canvas = viewRef.current;
    if (!canvas) return;
    const ctx = ctx2d(canvas);
    if (!ctx) return;
    const { scale, ox, oy } = view.current;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.setTransform(scale, 0, 0, scale, ox, oy);
    ctx.imageSmoothingEnabled = scale < 2;
    if (mode === "mask") {
      ctx.fillStyle = "#000";
      ctx.fillRect(0, 0, width, height);
      ctx.globalAlpha = 1;
      ctx.drawImage(maskRef.current, 0, 0);
    } else if (imgRef.current) {
      ctx.drawImage(imgRef.current, 0, 0, width, height);
      if (mode === "overlay") {
        ctx.globalAlpha = opacity;
        ctx.drawImage(maskRef.current, 0, 0);
        ctx.globalAlpha = 1;
      }
    }
    // polygon in progress
    if (polygon.length) {
      ctx.lineWidth = 1.5 / scale;
      ctx.strokeStyle = "#facc15";
      ctx.fillStyle = "rgba(250,204,21,0.2)";
      ctx.beginPath();
      polygon.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
      if (hover.current) ctx.lineTo(hover.current.x, hover.current.y);
      ctx.stroke();
      for (const [i, p] of polygon.entries()) {
        ctx.beginPath();
        ctx.arc(p.x, p.y, (i === 0 ? 5 : 3) / scale, 0, Math.PI * 2);
        ctx.fillStyle = i === 0 ? "#facc15" : "#fff";
        ctx.fill();
      }
    }
    // brush cursor
    if (hover.current && (tool === "brush" || tool === "eraser")) {
      ctx.beginPath();
      ctx.arc(hover.current.x, hover.current.y, brush / 2, 0, Math.PI * 2);
      ctx.lineWidth = 1 / scale;
      ctx.strokeStyle = tool === "eraser" ? "#fff" : "#ef4444";
      ctx.stroke();
    }
    ctx.setTransform(1, 0, 0, 1, 0, 0);
  }, [mode, opacity, polygon, tool, brush, width, height]);

  const fit = useCallback(() => {
    const canvas = viewRef.current;
    if (!canvas || !width || !height) return;
    const scale = Math.min(canvas.width / width, canvas.height / height) * 0.95 || 1;
    view.current = { scale, ox: (canvas.width - width * scale) / 2, oy: (canvas.height - height * scale) / 2 };
    setZoom(scale);
    redraw();
  }, [width, height, redraw]);

  // size the display canvas to its container
  useEffect(() => {
    const el = containerRef.current;
    const canvas = viewRef.current;
    if (!el || !canvas) return;
    const resize = () => {
      canvas.width = Math.max(100, el.clientWidth);
      canvas.height = Math.max(100, el.clientHeight);
      redraw();
    };
    resize();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(resize);
    ro.observe(el);
    return () => ro.disconnect();
  }, [redraw]);

  // load image + existing mask when the item changes
  useEffect(() => {
    let cancelled = false;
    maskRef.current = createCanvas(width, height);
    undo.current = [];
    setPolygon([]);
    setDirty(false);
    setLoading(true);
    setError(null);
    (async () => {
      try {
        const img = await loadImage(imageUrl);
        if (cancelled) return;
        imgRef.current = img;
        if (maskUrl) await loadMaskInto(maskRef.current, maskUrl);
      } catch (e) {
        if (!cancelled) setError(e instanceof Error ? e.message : String(e));
      } finally {
        if (!cancelled) {
          setLoading(false);
          fit();
        }
      }
    })();
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [imageUrl, maskUrl, width, height]);

  useEffect(redraw, [redraw]);

  // ------------------------------------------------------------------ editing primitives
  const snapshot = () => {
    const ctx = ctx2d(maskRef.current);
    if (!ctx) return;
    undo.current.push(ctx.getImageData(0, 0, width, height));
    if (undo.current.length > MAX_UNDO) undo.current.shift();
  };

  const stroke = (from: Pt, to: Pt) => {
    const ctx = ctx2d(maskRef.current);
    if (!ctx) return;
    ctx.globalCompositeOperation = tool === "eraser" ? "destination-out" : "source-over";
    ctx.strokeStyle = `rgb(${MASK_RGB.join(",")})`;
    ctx.fillStyle = ctx.strokeStyle;
    ctx.lineWidth = brush;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.beginPath();
    ctx.moveTo(from.x, from.y);
    ctx.lineTo(to.x, to.y);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(to.x, to.y, brush / 2, 0, Math.PI * 2);
    ctx.fill();
    ctx.globalCompositeOperation = "source-over";
    setDirty(true);
  };

  const closePolygon = useCallback(
    (pts: Pt[]) => {
      if (pts.length < 3) return;
      const ctx = ctx2d(maskRef.current);
      if (ctx) {
        snapshot();
        ctx.globalCompositeOperation = "source-over";
        ctx.fillStyle = `rgb(${MASK_RGB.join(",")})`;
        ctx.beginPath();
        pts.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
        ctx.closePath();
        ctx.fill();
        setDirty(true);
      }
      setPolygon([]);
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [width, height, setDirty],
  );

  const doUndo = () => {
    const prev = undo.current.pop();
    const ctx = ctx2d(maskRef.current);
    if (prev && ctx) {
      ctx.putImageData(prev, 0, 0);
      setDirty(true);
      redraw();
    }
  };

  const clear = () => {
    const ctx = ctx2d(maskRef.current);
    if (!ctx) return;
    snapshot();
    ctx.clearRect(0, 0, width, height);
    setDirty(true);
    redraw();
  };

  useImperativeHandle(ref, () => ({
    exportPng: () => exportMaskPng(maskRef.current),
    isEmpty: () => isMaskEmpty(maskRef.current),
    isDirty: () => dirtyRef.current,
    markSaved: () => setDirty(false),
    clear,
  }));

  // ------------------------------------------------------------------ pointer & wheel
  const toImage = (e: { clientX: number; clientY: number }): Pt => {
    const rect = viewRef.current!.getBoundingClientRect();
    const { scale, ox, oy } = view.current;
    return { x: (e.clientX - rect.left - ox) / scale, y: (e.clientY - rect.top - oy) / scale };
  };

  const onPointerDown = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    (e.target as HTMLElement).setPointerCapture?.(e.pointerId);
    if (e.button === 1 || tool === "pan" || spaceHeld.current) {
      panning.current = { x: e.clientX, y: e.clientY, ox: view.current.ox, oy: view.current.oy };
      return;
    }
    if (e.button !== 0) return;
    const p = toImage(e);
    if (tool === "polygon") {
      if (polygon.length >= 3) {
        const first = polygon[0];
        const dist = Math.hypot(first.x - p.x, first.y - p.y) * view.current.scale;
        if (dist < 10) {
          closePolygon(polygon);
          return;
        }
      }
      setPolygon((pts) => [...pts, p]);
      return;
    }
    snapshot();
    painting.current = { last: p };
    stroke(p, p);
    redraw();
  };

  const onPointerMove = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    if (panning.current) {
      view.current.ox = panning.current.ox + (e.clientX - panning.current.x);
      view.current.oy = panning.current.oy + (e.clientY - panning.current.y);
      redraw();
      return;
    }
    const p = toImage(e);
    hover.current = p;
    if (painting.current) {
      stroke(painting.current.last, p);
      painting.current.last = p;
    }
    redraw();
  };

  const onPointerUp = () => {
    painting.current = null;
    panning.current = null;
  };

  useEffect(() => {
    const canvas = viewRef.current;
    if (!canvas) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const v = view.current;
      const factor = Math.pow(1.0015, -e.deltaY);
      const scale = Math.min(40, Math.max(0.05, v.scale * factor));
      v.ox = mx - ((mx - v.ox) * scale) / v.scale;
      v.oy = my - ((my - v.oy) * scale) / v.scale;
      v.scale = scale;
      setZoom(scale);
      redraw();
    };
    canvas.addEventListener("wheel", onWheel, { passive: false });
    return () => canvas.removeEventListener("wheel", onWheel);
  }, [redraw]);

  // hold space to pan
  useEffect(() => {
    const down = (e: KeyboardEvent) => {
      if (e.code === "Space" && !(e.target instanceof HTMLInputElement)) {
        spaceHeld.current = true;
        e.preventDefault();
      }
    };
    const up = (e: KeyboardEvent) => {
      if (e.code === "Space") spaceHeld.current = false;
    };
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    return () => {
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
    };
  }, []);

  useHotkeys({
    b: () => setTool("brush"),
    e: () => setTool("eraser"),
    g: () => setTool("polygon"),
    h: () => setTool("pan"),
    "[": () => setBrush((b) => Math.max(1, Math.round(b / 1.25))),
    "]": () => setBrush((b) => Math.min(500, Math.round(b * 1.25) + 1)),
    m: () => setMode((m) => (m === "overlay" ? "image" : m === "image" ? "mask" : "overlay")),
    f: () => fit(),
    Enter: () => closePolygon(polygon),
    Escape: () => setPolygon([]),
    z: (e) => {
      if (e.ctrlKey || e.metaKey) {
        e.preventDefault();
        doUndo();
      }
    },
  });

  const toolBtn = (t: Tool, icon: ReactNode, label: string, key: string) => (
    <button
      type="button"
      title={`${label} (${key})`}
      aria-label={label}
      aria-pressed={tool === t}
      onClick={() => {
        setTool(t);
        force((x) => x + 1);
      }}
      className={clsx("flex items-center gap-1 rounded px-2 py-1 text-xs", tool === t ? "bg-indigo-600 text-white" : "bg-white text-slate-700 hover:bg-slate-100")}
    >
      {icon} {label}
    </button>
  );

  return (
    <div className="flex h-full flex-col">
      <div className="flex flex-wrap items-center gap-2 border-b border-slate-200 bg-slate-50 px-2 py-1.5">
        {toolBtn("brush", <Brush className="h-3.5 w-3.5" />, "Brush", "B")}
        {toolBtn("eraser", <Eraser className="h-3.5 w-3.5" />, "Eraser", "E")}
        {toolBtn("polygon", <Pentagon className="h-3.5 w-3.5" />, "Polygon", "G")}
        {toolBtn("pan", <Hand className="h-3.5 w-3.5" />, "Pan", "H")}
        <label className="flex items-center gap-1 text-xs text-slate-600">
          Size
          <input type="range" min={1} max={200} value={brush} onChange={(e) => setBrush(Number(e.target.value))} aria-label="Brush size" />
          <span className="w-8">{brush}px</span>
        </label>
        <label className="flex items-center gap-1 text-xs text-slate-600">
          Opacity
          <input type="range" min={0} max={1} step={0.05} value={opacity} onChange={(e) => setOpacity(Number(e.target.value))} aria-label="Mask opacity" />
        </label>
        <div className="flex overflow-hidden rounded border border-slate-300 text-xs">
          {(["overlay", "image", "mask"] as ViewMode[]).map((m) => (
            <button key={m} type="button" onClick={() => setMode(m)} className={clsx("px-2 py-1", mode === m ? "bg-slate-800 text-white" : "bg-white text-slate-700")} aria-pressed={mode === m}>
              {m === "overlay" ? <Eye className="inline h-3 w-3" /> : null} {m}
            </button>
          ))}
        </div>
        <button type="button" onClick={doUndo} className="rounded bg-white px-2 py-1 text-xs text-slate-700 hover:bg-slate-100" title="Undo (Ctrl+Z)">
          <Undo2 className="inline h-3.5 w-3.5" /> Undo
        </button>
        <button type="button" onClick={fit} className="rounded bg-white px-2 py-1 text-xs text-slate-700 hover:bg-slate-100" title="Fit (F)">
          <Maximize className="inline h-3.5 w-3.5" /> Fit
        </button>
        <span className="ml-auto text-xs text-slate-500">
          {width}×{height} · {(zoom * 100).toFixed(0)}%
          {polygon.length > 0 && ` · polygon: ${polygon.length} pts (Enter to close, Esc to cancel)`}
        </span>
      </div>
      <div ref={containerRef} className="checkerboard relative min-h-[420px] flex-1 overflow-hidden">
        <canvas
          ref={viewRef}
          data-testid="mask-canvas"
          className={clsx("absolute inset-0", tool === "pan" ? "cursor-grab" : "cursor-crosshair")}
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
          onPointerLeave={() => {
            hover.current = null;
            onPointerUp();
            redraw();
          }}
          onContextMenu={(e) => e.preventDefault()}
          onAuxClick={(e) => e.preventDefault()}
        />
        {loading && <div className="absolute inset-0 flex items-center justify-center bg-white/40 text-sm text-slate-600">Loading…</div>}
        {error && <div className="absolute inset-x-0 top-2 mx-auto w-fit rounded bg-rose-100 px-2 py-1 text-xs text-rose-800">{error}</div>}
      </div>
    </div>
  );
});
