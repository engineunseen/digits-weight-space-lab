/**
 * Stand 2.0 (64x64) deterministic preprocessing with:
 * 1. Automatic background polarity detection & inversion (handles black-on-white or white-on-black).
 * 2. Minimum-stroke / speck-noise filter so stray dots do not trigger spurious digit predictions.
 * 3. Aspect-preserving crop scaled to fit 44x44 inside 64x64, centered by center of mass (31.5, 31.5).
 */

export interface Preprocess64Result {
  input64x64: Float32Array;
  isEmpty: boolean;
  belowMinStroke: boolean;
  polarityInverted: boolean;
  activePixels: number;
  totalMass: number;
  bbox: { minX: number; minY: number; maxX: number; maxY: number } | null;
  targetSize: { width: number; height: number } | null;
  centerOfMass: { x: number; y: number } | null;
}

export function normalizePolarity(
  gray: Float32Array,
  width: number,
  height: number
): { normalized: Float32Array; inverted: boolean } {
  // Sample 2px perimeter ring to determine canvas background polarity
  let borderSum = 0;
  let borderCount = 0;
  for (let y = 0; y < height; y++) {
    const isTopBot = y < 2 || y >= height - 2;
    const row = y * width;
    for (let x = 0; x < width; x++) {
      if (isTopBot || x < 2 || x >= width - 2) {
        borderSum += gray[row + x];
        borderCount++;
      }
    }
  }
  const borderMean = borderCount > 0 ? borderSum / borderCount : 0;
  if (borderMean > 0.5) {
    const inv = new Float32Array(gray.length);
    for (let i = 0; i < gray.length; i++) {
      inv[i] = Math.min(1, Math.max(0, 1.0 - gray[i]));
    }
    return { normalized: inv, inverted: true };
  }
  return { normalized: gray, inverted: false };
}

export interface Preprocess64Options {
  minActiveRatio?: number;
  minSpanPx?: number;
  bypassMinStroke?: boolean;
  skipPolarityCheck?: boolean;
}

export function preprocessGrayscaleTo64x64(
  rawGray: Float32Array,
  width: number,
  height: number,
  options: Preprocess64Options = {}
): Preprocess64Result {
  const { normalized, inverted } = options.skipPolarityCheck
    ? { normalized: rawGray, inverted: false }
    : normalizePolarity(rawGray, width, height);

  const threshold = 0.08;
  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;
  let activePixels = 0;
  let rawMass = 0;

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const v = normalized[row + x];
      if (v > threshold) {
        activePixels++;
        rawMass += v;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  const out = new Float32Array(64 * 64);
  if (maxX < minX || maxY < minY || activePixels === 0) {
    return {
      input64x64: out,
      isEmpty: true,
      belowMinStroke: false,
      polarityInverted: inverted,
      activePixels: 0,
      totalMass: 0,
      bbox: null,
      targetSize: null,
      centerOfMass: null,
    };
  }

  const cropW = maxX - minX + 1;
  const cropH = maxY - minY + 1;

  // Minimum stroke filter: ignore tiny accidental dots / specks
  if (!options.bypassMinStroke) {
    const minActive = Math.max(8, Math.round(width * height * (options.minActiveRatio ?? 0.00035)));
    const minSpan = options.minSpanPx ?? Math.max(4, Math.round(Math.min(width, height) * 0.05));
    if (activePixels < minActive && Math.max(cropW, cropH) < minSpan) {
      return {
        input64x64: out,
        isEmpty: true,
        belowMinStroke: true,
        polarityInverted: inverted,
        activePixels,
        totalMass: rawMass,
        bbox: { minX, minY, maxX, maxY },
        targetSize: null,
        centerOfMass: null,
      };
    }
  }

  // Fit inside 44x44 box (leaving clean 10px margin on 64x64 grid) preserving aspect ratio
  const scale = 44.0 / Math.max(cropW, cropH);
  const targetW = Math.min(44, Math.max(1, Math.round(cropW * scale)));
  const targetH = Math.min(44, Math.max(1, Math.round(cropH * scale)));

  const patch = new Float64Array(targetW * targetH);
  let totalMass = 0;
  let sumX = 0;
  let sumY = 0;

  const sample = (x: number, y: number): number => {
    if (x < 0 || x >= width || y < 0 || y >= height) return 0;
    return normalized[y * width + x];
  };

  for (let dy = 0; dy < targetH; dy++) {
    const sy = ((dy + 0.5) * cropH) / targetH - 0.5 + minY;
    const y0 = Math.floor(sy);
    const y1 = y0 + 1;
    const wy = sy - y0;

    for (let dx = 0; dx < targetW; dx++) {
      const sx = ((dx + 0.5) * cropW) / targetW - 0.5 + minX;
      const x0 = Math.floor(sx);
      const x1 = x0 + 1;
      const wx = sx - x0;

      const v00 = sample(x0, y0);
      const v10 = sample(x1, y0);
      const v01 = sample(x0, y1);
      const v11 = sample(x1, y1);
      const v = (1 - wy) * ((1 - wx) * v00 + wx * v10) + wy * ((1 - wx) * v01 + wx * v11);

      patch[dy * targetW + dx] = v;
      totalMass += v;
      sumX += dx * v;
      sumY += dy * v;
    }
  }

  const comX = totalMass > 0 ? sumX / totalMass : (targetW - 1) / 2;
  const comY = totalMass > 0 ? sumY / totalMass : (targetH - 1) / 2;

  const offsetX = Math.max(0, Math.min(64 - targetW, Math.round(31.5 - comX)));
  const offsetY = Math.max(0, Math.min(64 - targetH, Math.round(31.5 - comY)));

  for (let dy = 0; dy < targetH; dy++) {
    const oy = dy + offsetY;
    for (let dx = 0; dx < targetW; dx++) {
      const ox = dx + offsetX;
      const val = Math.min(1.0, Math.max(0.0, patch[dy * targetW + dx]));
      out[oy * 64 + ox] = Math.fround(val);
    }
  }

  return {
    input64x64: out,
    isEmpty: false,
    belowMinStroke: false,
    polarityInverted: inverted,
    activePixels,
    totalMass,
    bbox: { minX, minY, maxX, maxY },
    targetSize: { width: targetW, height: targetH },
    centerOfMass: { x: comX + offsetX, y: comY + offsetY },
  };
}

/**
 * Bilinear upsample of raw 28x28 MNIST sample into padded 64x64 frame (keeps relative scale/position).
 */
export function upsample28To64(src28: ArrayLike<number>, srcOffset = 0, out64?: Float32Array, outOffset = 0): Float32Array {
  const dst = out64 ?? new Float32Array(4096);
  // Map 28x28 tightly to centered 56x56 inside 64x64 (4px outer border) for sharp 2x resolution
  // Actually mapping 28 -> 48 centered (8px margin) or 28 -> 62? Look: in MNIST, digit sits in 20x20 inside 28x28 (~71%).
  // If we map 28x28 -> 64x64 directly (scale = 64/28 = 2.2857x), then 20x20 becomes ~45.7x45.7 inside 64x64 — matching 44x44 in our canvas preprocessor!
  const scale = 28 / 64;
  for (let y = 0; y < 64; y++) {
    const sy = (y + 0.5) * scale - 0.5;
    const y0 = Math.floor(sy);
    const y1 = y0 + 1;
    const wy = sy - y0;
    const y0c = y0 < 0 ? 0 : y0 >= 28 ? 27 : y0;
    const y1c = y1 < 0 ? 0 : y1 >= 28 ? 27 : y1;

    for (let x = 0; x < 64; x++) {
      const sx = (x + 0.5) * scale - 0.5;
      const x0 = Math.floor(sx);
      const x1 = x0 + 1;
      const wx = sx - x0;
      const x0c = x0 < 0 ? 0 : x0 >= 28 ? 27 : x0;
      const x1c = x1 < 0 ? 0 : x1 >= 28 ? 27 : x1;

      const v00 = src28[srcOffset + y0c * 28 + x0c];
      const v10 = src28[srcOffset + y0c * 28 + x1c];
      const v01 = src28[srcOffset + y1c * 28 + x0c];
      const v11 = src28[srcOffset + y1c * 28 + x1c];
      const v = (1 - wy) * ((1 - wx) * v00 + wx * v10) + wy * ((1 - wx) * v01 + wx * v11);
      dst[outOffset + y * 64 + x] = Math.fround(v);
    }
  }
  return dst;
}

export function rgbaImageDataToGrayscale(data: Uint8ClampedArray): Float32Array {
  const len = data.length / 4;
  const gray = new Float32Array(len);
  for (let i = 0; i < len; i++) {
    const r = data[i * 4];
    const g = data[i * 4 + 1];
    const b = data[i * 4 + 2];
    gray[i] = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0;
  }
  return gray;
}
