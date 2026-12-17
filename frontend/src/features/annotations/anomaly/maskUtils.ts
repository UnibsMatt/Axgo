// Mask helpers. The editor keeps the mask as an RGBA canvas at native image resolution where
// painted pixels are opaque red and background is transparent. Persisted masks are binary PNGs
// (white = defect, black = background) — the Anomalib ground-truth convention.

export const MASK_RGB: [number, number, number] = [239, 68, 68];

export function createCanvas(width: number, height: number): HTMLCanvasElement {
  const c = document.createElement("canvas");
  c.width = width;
  c.height = height;
  return c;
}

export function ctx2d(canvas: HTMLCanvasElement): CanvasRenderingContext2D | null {
  try {
    return canvas.getContext("2d", { willReadFrequently: true });
  } catch {
    return null;
  }
}

export function loadImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Failed to load ${url}`));
    img.src = url;
  });
}

/** Draw a persisted binary mask (white = defect) into the editable RGBA mask canvas. */
export async function loadMaskInto(mask: HTMLCanvasElement, url: string): Promise<void> {
  const img = await loadImage(url);
  const ctx = ctx2d(mask);
  if (!ctx) return;
  const tmp = createCanvas(mask.width, mask.height);
  const tctx = ctx2d(tmp);
  if (!tctx) return;
  tctx.drawImage(img, 0, 0, mask.width, mask.height);
  const src = tctx.getImageData(0, 0, mask.width, mask.height);
  const out = ctx.createImageData(mask.width, mask.height);
  for (let i = 0; i < src.data.length; i += 4) {
    const v = Math.max(src.data[i], src.data[i + 1], src.data[i + 2]);
    if (v > 127) {
      out.data[i] = MASK_RGB[0];
      out.data[i + 1] = MASK_RGB[1];
      out.data[i + 2] = MASK_RGB[2];
      out.data[i + 3] = 255;
    }
  }
  ctx.putImageData(out, 0, 0);
}

export function isMaskEmpty(mask: HTMLCanvasElement): boolean {
  const ctx = ctx2d(mask);
  if (!ctx) return true;
  const data = ctx.getImageData(0, 0, mask.width, mask.height).data;
  for (let i = 3; i < data.length; i += 4) if (data[i] > 0) return false;
  return true;
}

/** Convert the editable mask to a binary PNG (white = defect, black = background). */
export function exportMaskPng(mask: HTMLCanvasElement): Promise<Blob> {
  const out = createCanvas(mask.width, mask.height);
  const octx = ctx2d(out);
  const mctx = ctx2d(mask);
  if (!octx || !mctx) return Promise.reject(new Error("Canvas is not supported in this browser"));
  const src = mctx.getImageData(0, 0, mask.width, mask.height);
  const dst = octx.createImageData(mask.width, mask.height);
  for (let i = 0; i < src.data.length; i += 4) {
    const v = src.data[i + 3] > 0 ? 255 : 0;
    dst.data[i] = v;
    dst.data[i + 1] = v;
    dst.data[i + 2] = v;
    dst.data[i + 3] = 255;
  }
  octx.putImageData(dst, 0, 0);
  return new Promise((resolve, reject) => out.toBlob((b) => (b ? resolve(b) : reject(new Error("PNG encoding failed"))), "image/png"));
}
