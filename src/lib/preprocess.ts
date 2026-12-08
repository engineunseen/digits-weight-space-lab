/**
 * Deterministic MNIST-compatible preprocessing.
 * Must stay bit-for-bit aligned with tests/parity_test.py:
 * 1. Find bounding box of pixels > 0.002 on grayscale [0, 1] canvas.
 * 2. Bilinearly resize crop to fit within 20x20 preserving aspect ratio.
 * 3. Place into 28x28 grid so center of mass aligns with (13.5, 13.5)
 *    without clipping outside [0, 27].
 */

export interface PreprocessResult {
  input28x28: Float32Array;
  isEmpty: boolean;
  bbox: { minX: number; minY: number; maxX: number; maxY: number } | null;
  targetSize: { width: number; height: number } | null;
  centerOfMass: { x: number; y: number } | null;
}

export function preprocessGrayscaleToMnist28x28(
  gray: ArrayLike<number>,
  width: number,
  height: number
): PreprocessResult {
  const threshold = 0.002;
  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      if (gray[row + x] > threshold) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  const out = new Float32Array(784);
  if (maxX < minX || maxY < minY) {
    return {
      input28x28: out,
      isEmpty: true,
      bbox: null,
      targetSize: null,
      centerOfMass: null,
    };
  }

  const cropW = maxX - minX + 1;
  const cropH = maxY - minY + 1;
  const scale = 20.0 / Math.max(cropW, cropH);
  const targetW = Math.min(20, Math.max(1, Math.round(cropW * scale)));
  const targetH = Math.min(20, Math.max(1, Math.round(cropH * scale)));

  const patch = new Float64Array(targetW * targetH);
  let totalMass = 0.0;
  let sumX = 0.0;
  let sumY = 0.0;

  const sample = (x: number, y: number): number => {
    if (x < 0 || x >= width || y < 0 || y >= height) return 0.0;
    return gray[y * width + x];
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

      const v =
        (1.0 - wy) * ((1.0 - wx) * v00 + wx * v10) +
        wy * ((1.0 - wx) * v01 + wx * v11);

      patch[dy * targetW + dx] = v;
      totalMass += v;
      sumX += dx * v;
      sumY += dy * v;
    }
  }

  const comX = totalMass > 0 ? sumX / totalMass : (targetW - 1) / 2.0;
  const comY = totalMass > 0 ? sumY / totalMass : (targetH - 1) / 2.0;

  const offsetX = Math.max(0, Math.min(28 - targetW, Math.round(13.5 - comX)));
  const offsetY = Math.max(0, Math.min(28 - targetH, Math.round(13.5 - comY)));

  for (let dy = 0; dy < targetH; dy++) {
    const oy = dy + offsetY;
    for (let dx = 0; dx < targetW; dx++) {
      const ox = dx + offsetX;
      const val = Math.min(1.0, Math.max(0.0, patch[dy * targetW + dx]));
      out[oy * 28 + ox] = Math.fround(val);
    }
  }

  return {
    input28x28: out,
    isEmpty: false,
    bbox: { minX, minY, maxX, maxY },
    targetSize: { width: targetW, height: targetH },
    centerOfMass: { x: comX + offsetX, y: comY + offsetY },
  };
}

export function rgbaImageDataToGrayscale(data: Uint8ClampedArray): Float32Array {
  const len = data.length / 4;
  const gray = new Float32Array(len);
  for (let i = 0; i < len; i++) {
    // White stroke on black background: luminance or red channel
    const r = data[i * 4];
    const g = data[i * 4 + 1];
    const b = data[i * 4 + 2];
    gray[i] = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0;
  }
  return gray;
}
