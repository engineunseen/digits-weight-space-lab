/**
 * Deterministic 28x28 distortion families and OOD generators.
 * Mirrors standard MNIST distortion benchmarks:
 *   narrow, wide, rot45, rot90, shear, thick
 * Plus OOD generators:
 *   ood_noise, ood_scribble
 */

export const DISTORTION_FAMILIES = [
  'narrow',
  'wide',
  'rot45',
  'rot90',
  'shear',
  'thick',
] as const;

export type DistortionFamily = (typeof DISTORTION_FAMILIES)[number];

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sampleBilinear(
  src: ArrayLike<number>,
  srcOffset: number,
  sx: number,
  sy: number
): number {
  if (sx < -0.5 || sx > 27.5 || sy < -0.5 || sy > 27.5) return 0;
  const x0 = Math.floor(sx);
  const y0 = Math.floor(sy);
  const wx = sx - x0;
  const wy = sy - y0;

  const get = (x: number, y: number): number => {
    if (x < 0 || x >= 28 || y < 0 || y >= 28) return 0;
    return src[srcOffset + y * 28 + x];
  };

  const v00 = get(x0, y0);
  const v10 = get(x0 + 1, y0);
  const v01 = get(x0, y0 + 1);
  const v11 = get(x0 + 1, y0 + 1);

  return (
    (1 - wy) * ((1 - wx) * v00 + wx * v10) +
    wy * ((1 - wx) * v01 + wx * v11)
  );
}

export function applyDistortion28x28(
  src: ArrayLike<number>,
  srcOffset: number,
  family: DistortionFamily,
  out: Float32Array,
  outOffset: number
): void {
  const cx = 13.5;
  const cy = 13.5;

  if (family === 'thick') {
    // 3x3 morphological dilation blended strongly with original stroke
    for (let y = 0; y < 28; y++) {
      for (let x = 0; x < 28; x++) {
        let maxVal = 0;
        for (let dy = -1; dy <= 1; dy++) {
          const ny = y + dy;
          if (ny < 0 || ny >= 28) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const nx = x + dx;
            if (nx < 0 || nx >= 28) continue;
            const v = src[srcOffset + ny * 28 + nx];
            if (v > maxVal) maxVal = v;
          }
        }
        const orig = src[srcOffset + y * 28 + x];
        out[outOffset + y * 28 + x] = Math.min(1, 0.8 * maxVal + 0.2 * orig);
      }
    }
    return;
  }

  if (family === 'rot90') {
    for (let y = 0; y < 28; y++) {
      for (let x = 0; x < 28; x++) {
        // 90 deg clockwise around center
        const sx = y;
        const sy = 27 - x;
        out[outOffset + y * 28 + x] = src[srcOffset + sy * 28 + sx];
      }
    }
    return;
  }

  const cos45 = Math.SQRT1_2;
  const sin45 = Math.SQRT1_2;

  for (let y = 0; y < 28; y++) {
    const dy = y - cy;
    for (let x = 0; x < 28; x++) {
      const dx = x - cx;
      let sx = x;
      let sy = y;

      if (family === 'narrow') {
        sx = cx + dx / 0.55;
        sy = y;
      } else if (family === 'wide') {
        sx = cx + dx / 1.45;
        sy = y;
      } else if (family === 'rot45') {
        sx = cx + dx * cos45 + dy * sin45;
        sy = cy - dx * sin45 + dy * cos45;
      } else if (family === 'shear') {
        sx = cx + dx - 0.5 * dy;
        sy = y;
      }

      out[outOffset + y * 28 + x] = sampleBilinear(src, srcOffset, sx, sy);
    }
  }
}

export function generateOodNoiseSet(count: number, seed: number): Float32Array {
  const rng = mulberry32(seed);
  const out = new Float32Array(count * 784);
  for (let n = 0; n < count; n++) {
    const base = n * 784;
    const mode = n % 2;
    for (let i = 0; i < 784; i++) {
      if (mode === 0) {
        // Sparse impulse + uniform noise
        out[base + i] = rng() < 0.35 ? rng() : 0;
      } else {
        // Dense uniform noise
        out[base + i] = rng() * 0.9;
      }
    }
  }
  return out;
}

export function generateOodScribbleSet(count: number, seed: number): Float32Array {
  const rng = mulberry32(seed);
  const out = new Float32Array(count * 784);
  for (let n = 0; n < count; n++) {
    const base = n * 784;
    const segments = 3 + Math.floor(rng() * 5);
    const radius = 1.1 + rng() * 0.9;
    let x0 = 3 + rng() * 22;
    let y0 = 3 + rng() * 22;
    for (let s = 0; s < segments; s++) {
      const x1 = 2 + rng() * 24;
      const y1 = 2 + rng() * 24;
      const steps = Math.max(4, Math.ceil(Math.hypot(x1 - x0, y1 - y0) * 2));
      for (let t = 0; t <= steps; t++) {
        const u = t / steps;
        const cx = x0 + (x1 - x0) * u;
        const cy = y0 + (y1 - y0) * u;
        for (let py = Math.max(0, Math.floor(cy - radius - 1)); py <= Math.min(27, Math.ceil(cy + radius + 1)); py++) {
          for (let px = Math.max(0, Math.floor(cx - radius - 1)); px <= Math.min(27, Math.ceil(cx + radius + 1)); px++) {
            const d = Math.hypot(px - cx, py - cy);
            if (d <= radius) {
              const val = Math.min(1, 1 - Math.pow(d / radius, 2));
              if (val > out[base + py * 28 + px]) {
                out[base + py * 28 + px] = val;
              }
            }
          }
        }
      }
      x0 = x1;
      y0 = y1;
    }
  }
  return out;
}
