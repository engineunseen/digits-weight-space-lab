import { preprocessGrayscaleTo64x64, upsample28To64 } from '../src/lib/preprocess64.ts';

export type DistortionFamily64 =
  | 'narrow'
  | 'squashed'
  | 'wide'
  | 'rot45'
  | 'rot90'
  | 'shear'
  | 'thick'
  | 'thin';

export const DISTORTION_FAMILIES_64: DistortionFamily64[] = [
  'narrow',
  'squashed',
  'wide',
  'rot45',
  'rot90',
  'shear',
  'thick',
  'thin',
];

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sampleBilinear64(src: Float32Array, off: number, x: number, y: number): number {
  if (x < -0.5 || x > 63.5 || y < -0.5 || y > 63.5) return 0;
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const wx = x - x0;
  const wy = y - y0;
  const x1 = x0 + 1;
  const y1 = y0 + 1;
  const y0Ok = y0 >= 0 && y0 < 64;
  const y1Ok = y1 >= 0 && y1 < 64;
  const x0Ok = x0 >= 0 && x0 < 64;
  const x1Ok = x1 >= 0 && x1 < 64;
  const v00 = y0Ok && x0Ok ? src[off + y0 * 64 + x0] : 0;
  const v10 = y0Ok && x1Ok ? src[off + y0 * 64 + x1] : 0;
  const v01 = y1Ok && x0Ok ? src[off + y1 * 64 + x0] : 0;
  const v11 = y1Ok && x1Ok ? src[off + y1 * 64 + x1] : 0;
  return (1 - wy) * ((1 - wx) * v00 + wx * v10) + wy * ((1 - wx) * v01 + wx * v11);
}

function dilateOrErode64(src: Float32Array, dst: Float32Array, dstOff: number, mode: 'dilate1' | 'dilate2' | 'erode1') {
  if (mode === 'erode1') {
    for (let y = 0; y < 64; y++) {
      const yBase = y * 64;
      for (let x = 0; x < 64; x++) {
        const c = src[yBase + x];
        if (c === 0) {
          dst[dstOff + yBase + x] = 0;
          continue;
        }
        let minV = 1.0;
        for (let dy = -1; dy <= 1; dy++) {
          const yy = y + dy;
          if (yy < 0 || yy >= 64) { minV = 0; break; }
          const row = yy * 64;
          for (let dx = -1; dx <= 1; dx++) {
            const xx = x + dx;
            if (xx < 0 || xx >= 64) { minV = 0; break; }
            const v = src[row + xx];
            if (v < minV) minV = v;
          }
          if (minV === 0) break;
        }
        dst[dstOff + yBase + x] = Math.min(1, 0.75 * minV + 0.25 * c);
      }
    }
    return;
  }
  const rad = mode === 'dilate2' ? 2 : 1;
  const maxR2 = mode === 'dilate2' ? 5 : 2;
  for (let y = 0; y < 64; y++) {
    const yBase = y * 64;
    for (let x = 0; x < 64; x++) {
      let maxV = 0;
      let sum = 0;
      let cnt = 0;
      for (let dy = -rad; dy <= rad; dy++) {
        const yy = y + dy;
        if (yy < 0 || yy >= 64) continue;
        const row = yy * 64;
        for (let dx = -rad; dx <= rad; dx++) {
          const xx = x + dx;
          if (xx < 0 || xx >= 64) continue;
          if (dx * dx + dy * dy <= maxR2) {
            const v = src[row + xx];
            if (v > maxV) maxV = v;
            sum += v;
            cnt++;
          }
        }
      }
      dst[dstOff + yBase + x] = maxV === 0 ? 0 : Math.min(1, 0.88 * maxV + 0.12 * (cnt > 0 ? sum / cnt : 0));
    }
  }
}

export function applyDistortion64(
  src: Float32Array,
  srcOffset: number,
  family: DistortionFamily64,
  dst: Float32Array,
  dstOffset: number
): void {
  const cx = 31.5;
  const cy = 31.5;

  if (family === 'rot90') {
    for (let y = 0; y < 64; y++) {
      for (let x = 0; x < 64; x++) {
        dst[dstOffset + y * 64 + x] = src[srcOffset + x * 64 + (63 - y)];
      }
    }
    return;
  }

  if (family === 'thick') {
    const tmp = new Float32Array(4096);
    for (let i = 0; i < 4096; i++) tmp[i] = src[srcOffset + i];
    dilateOrErode64(tmp, dst, dstOffset, 'dilate2');
    return;
  }

  if (family === 'thin') {
    const tmp = new Float32Array(4096);
    for (let i = 0; i < 4096; i++) tmp[i] = src[srcOffset + i];
    dilateOrErode64(tmp, dst, dstOffset, 'erode1');
    return;
  }

  const cos45 = Math.cos(-Math.PI / 4);
  const sin45 = Math.sin(-Math.PI / 4);
  const raw = new Float32Array(4096);

  for (let y = 0; y < 64; y++) {
    const dy = y - cy;
    for (let x = 0; x < 64; x++) {
      const dx = x - cx;
      let sx = x;
      let sy = y;

      if (family === 'narrow') {
        sx = cx + dx / 0.42;
        sy = cy + dy;
      } else if (family === 'squashed') {
        sx = cx + dx;
        sy = cy + dy / 0.44;
      } else if (family === 'wide') {
        sx = cx + dx / 1.48;
        sy = cy + dy / 0.78;
      } else if (family === 'shear') {
        sx = cx + dx - 0.42 * dy;
        sy = cy + dy;
      } else if (family === 'rot45') {
        sx = cx + dx * cos45 - dy * sin45;
        sy = cy + dx * sin45 + dy * cos45;
      }

      raw[y * 64 + x] = Math.fround(sampleBilinear64(src, srcOffset, sx, sy));
    }
  }

  // Align non-rot90 warps with the same aspect-preserving 44x44 COM preprocessor used on live canvas
  if (family === 'rot45' || family === 'wide' || family === 'narrow' || family === 'squashed' || family === 'shear') {
    const prep = preprocessGrayscaleTo64x64(raw, 64, 64, { skipPolarityCheck: true, bypassMinStroke: true });
    if (!prep.isEmpty) {
      dst.set(prep.input64x64, dstOffset);
      return;
    }
  }
  dst.set(raw, dstOffset);
}

function drawCanvasSeg(
  canvas: Float32Array,
  S: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  width: number,
  intensity: number,
  softness = 0.28
): void {
  const dist = Math.hypot(x1 - x0, y1 - y0);
  const steps = Math.max(4, Math.ceil(dist * 1.4));
  const r = width * 0.5;
  const r2 = r * r;
  const rad = Math.ceil(r + 1.2);
  const inner = 1.0 - softness;
  for (let s = 0; s <= steps; s++) {
    const t = s / steps;
    const px = x0 + (x1 - x0) * t;
    const py = y0 + (y1 - y0) * t;
    const minX = Math.max(0, Math.floor(px - rad));
    const maxX = Math.min(S - 1, Math.ceil(px + rad));
    const minY = Math.max(0, Math.floor(py - rad));
    const maxY = Math.min(S - 1, Math.ceil(py + rad));
    for (let yy = minY; yy <= maxY; yy++) {
      for (let xx = minX; xx <= maxX; xx++) {
        const d2 = (xx - px) * (xx - px) + (yy - py) * (yy - py);
        if (d2 <= r2) {
          const edge = Math.sqrt(d2) / Math.max(0.5, r);
          const val = intensity * (edge < inner ? 1.0 : Math.max(0, (1.0 - edge) / Math.max(0.08, softness)));
          const idx = yy * S + xx;
          if (val > canvas[idx]) canvas[idx] = val;
        }
      }
    }
  }
}

function drawCanvasPolyline(
  canvas: Float32Array,
  S: number,
  pts: Array<[number, number]>,
  width: number,
  intensity: number,
  softness: number
): void {
  for (let i = 0; i < pts.length - 1; i++) {
    drawCanvasSeg(canvas, S, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], width, intensity, softness);
  }
}

function renderVectorDigit96(
  digit: number,
  rng: () => number,
  strokeW: number,
  sx: number,
  sy: number,
  angleDeg: number,
  shear: number
): Float32Array {
  const S = 96;
  const canvas = new Float32Array(S * S);
  const intensity = 0.85 + rng() * 0.15;
  const softness = 0.18 + rng() * 0.28;
  const rad = (angleDeg * Math.PI) / 180;
  const cosA = Math.cos(rad);
  const sinA = Math.sin(rad);

  const xf = (x: number, y: number): [number, number] => {
    const jx = x + (rng() - 0.5) * 3.0;
    const jy = y + (rng() - 0.5) * 3.0;
    const dx = jx * sx + shear * jy;
    const dy = jy * sy;
    return [48 + dx * cosA - dy * sinA, 48 + dx * sinA + dy * cosA];
  };

  const arcPts = (cx: number, cy: number, rx: number, ry: number, a0: number, a1: number, steps = 16): Array<[number, number]> => {
    const pts: Array<[number, number]> = [];
    for (let i = 0; i <= steps; i++) {
      const a = a0 + (i / steps) * (a1 - a0);
      pts.push(xf(cx + rx * Math.cos(a), cy + ry * Math.sin(a)));
    }
    return pts;
  };

  if (digit === 0) {
    const rx = 18 + rng() * 8;
    const ry = 25 + rng() * 7;
    drawCanvasPolyline(canvas, S, arcPts(0, 0, rx, ry, 0, Math.PI * 2, 24), strokeW, intensity, softness);
    if (rng() < 0.06) {
      const [dx, dy] = xf((rng() - 0.5) * 4, (rng() - 0.5) * 4);
      drawCanvasSeg(canvas, S, dx, dy, dx + 0.5, dy + 0.5, Math.max(2.0, strokeW * 0.7), intensity, softness);
    }
  } else if (digit === 1) {
    const style = rng();
    if (style < 0.60) {
      // Prominent European handwritten '1': long down-left top serif flag + slanted or straight stem
      const apexX = 4 + rng() * 8;
      const apexY = -31 + rng() * 3;
      const flagX = -15 - rng() * 14;
      const flagY = -8 + rng() * 16;
      const botX = (rng() - 0.5) * 14;
      const botY = 30 + rng() * 3;
      drawCanvasPolyline(canvas, S, [xf(flagX, flagY), xf(apexX, apexY), xf(botX, botY)], strokeW, intensity, softness);
      if (rng() < 0.30) {
        const bw = 10 + rng() * 6;
        drawCanvasPolyline(canvas, S, [xf(botX - bw, botY), xf(botX + bw, botY)], strokeW, intensity, softness);
      }
    } else if (style < 0.80) {
      // Medium top hook '1'
      const [xTop, yTop] = [2 + rng() * 4, -30];
      drawCanvasPolyline(canvas, S, [xf(-11 - rng() * 5, -17 + rng() * 5), xf(xTop, yTop), xf(0, 30)], strokeW, intensity, softness);
      if (rng() < 0.35) drawCanvasPolyline(canvas, S, [xf(-12, 30), xf(14, 30)], strokeW, intensity, softness);
    } else {
      // Plain bar '1'
      drawCanvasPolyline(canvas, S, [xf(0, -30), xf(0, 30)], strokeW, intensity, softness);
      if (rng() < 0.25) drawCanvasPolyline(canvas, S, [xf(-12, 30), xf(14, 30)], strokeW, intensity, softness);
    }
  } else if (digit === 2) {
    const top = arcPts(0, -14, 18, 15, -Math.PI * 0.9, Math.PI * 0.15, 14);
    top.push(xf(-19, 28), xf(20, 28));
    drawCanvasPolyline(canvas, S, top, strokeW, intensity, softness);
  } else if (digit === 3) {
    const top = arcPts(0, -14, 18, 13, -Math.PI * 0.85, Math.PI * 0.52, 12);
    const bot = arcPts(0, 14, 20, 15, -Math.PI * 0.52, Math.PI * 0.88, 14);
    drawCanvasPolyline(canvas, S, top, strokeW, intensity, softness);
    drawCanvasPolyline(canvas, S, bot, strokeW, intensity, softness);
  } else if (digit === 4) {
    if (rng() < 0.55) {
      drawCanvasPolyline(canvas, S, [xf(10, -28), xf(-18, 8), xf(22, 8)], strokeW, intensity, softness);
      drawCanvasPolyline(canvas, S, [xf(11, -28), xf(11, 28)], strokeW, intensity, softness);
    } else {
      drawCanvasPolyline(canvas, S, [xf(-15, -28), xf(-15, 6), xf(21, 6)], strokeW, intensity, softness);
      drawCanvasPolyline(canvas, S, [xf(14, -28), xf(14, 28)], strokeW, intensity, softness);
    }
  } else if (digit === 5) {
    const top = [xf(18, -28), xf(-16, -28), xf(-18, -4)];
    const bot = arcPts(-1, 13, 19, 16, -Math.PI * 0.6, Math.PI * 0.85, 14);
    drawCanvasPolyline(canvas, S, [...top, ...bot], strokeW, intensity, softness);
  } else if (digit === 6) {
    const curve = arcPts(3, -4, 20, 26, -Math.PI * 0.35, -Math.PI * 1.35, 16);
    const loop = arcPts(0, 13, 18, 16, -Math.PI, Math.PI, 18);
    drawCanvasPolyline(canvas, S, curve, strokeW, intensity, softness);
    drawCanvasPolyline(canvas, S, loop, strokeW, intensity, softness);
  } else if (digit === 7) {
    if (rng() < 0.35) {
      drawCanvasPolyline(canvas, S, [xf(-20, -16), xf(-20, -28), xf(20, -28), xf(-6, 30)], strokeW, intensity, softness);
    } else {
      drawCanvasPolyline(canvas, S, [xf(-20, -28), xf(20, -28), xf(-6, 30)], strokeW, intensity, softness);
    }
    if (rng() < 0.40) drawCanvasPolyline(canvas, S, [xf(-8, 2), xf(12, 2)], strokeW, intensity, softness);
  } else if (digit === 8) {
    drawCanvasPolyline(canvas, S, arcPts(0, -14, 16, 13, 0, Math.PI * 2, 18), strokeW, intensity, softness);
    drawCanvasPolyline(canvas, S, arcPts(0, 14, 19, 15, 0, Math.PI * 2, 18), strokeW, intensity, softness);
  } else {
    drawCanvasPolyline(canvas, S, arcPts(-1, -13, 18, 15, 0, Math.PI * 2, 18), strokeW, intensity, softness);
    drawCanvasPolyline(canvas, S, [xf(17, -14), xf(10, 30)], strokeW, intensity, softness);
  }
  return canvas;
}

function downsample64To28Buf(src64: Float32Array, out28: Float32Array): void {
  const scale = 64 / 28;
  for (let y = 0; y < 28; y++) {
    const sy = Math.min(63, Math.max(0, (y + 0.5) * scale - 0.5));
    for (let x = 0; x < 28; x++) {
      const sx = Math.min(63, Math.max(0, (x + 0.5) * scale - 0.5));
      out28[y * 28 + x] = sampleBilinear64(src64, 0, sx, sy);
    }
  }
}

/**
 * Generates rich, canvas-aligned multi-domain digit augmentations for training Base CNN 3.1.
 * Mixes crisp HTML5-pen-matched MNIST strokes, parametric vector digits 0-9 (including European slanted 1),
 * and soft 28x28 MNIST warps + thick/thin morphology so Conv1 generalizes robustly across pen styles.
 */
export function generateAugmentedDigit64(
  trainAll28: Float32Array,
  digitIdx: number,
  digitLabel: number,
  rng: () => number,
  out64: Float32Array,
  outOffset: number,
  scratchA = new Float32Array(4096),
  scratchB = new Float32Array(4096)
): void {
  const u = rng();
  let sx = 1.0;
  let sy = 1.0;
  let angleDeg = 0;
  let shear = 0;
  let morphMode: 'none' | 'dilate1' | 'dilate2' | 'erode1' = 'none';

  let postDilate2 = false;

  if (u < 0.24) {
    // Near-upright clean MNIST + light thin/dilate1 morphology
    angleDeg = (rng() - 0.5) * 12;
    sx = 0.90 + rng() * 0.22;
    sy = 0.90 + rng() * 0.22;
    const m = rng();
    morphMode = m < 0.18 ? 'erode1' : m < 0.36 ? 'dilate1' : 'none';
  } else if (u < 0.34) {
    // Dedicated thick (dilate2) coverage matching both normalized thick pens & expanded dilate2 benchmarks
    angleDeg = (rng() - 0.5) * 18;
    sx = 0.85 + rng() * 0.30;
    sy = 0.85 + rng() * 0.30;
    if (rng() < 0.55) {
      morphMode = 'dilate2';
    } else {
      morphMode = 'none';
      postDilate2 = true;
    }
  } else if (u < 0.49) {
    // Narrow
    sx = 0.30 + rng() * 0.38;
    sy = 0.85 + rng() * 0.22;
    angleDeg = (rng() - 0.5) * 26;
    const m = rng();
    morphMode = m < 0.22 ? 'erode1' : m < 0.50 ? 'dilate1' : 'none';
  } else if (u < 0.62) {
    // Squashed
    sx = 0.85 + rng() * 0.35;
    sy = 0.36 + rng() * 0.34;
    angleDeg = (rng() - 0.5) * 24;
    const m = rng();
    morphMode = m < 0.25 ? 'erode1' : m < 0.55 ? 'dilate1' : 'none';
  } else if (u < 0.82) {
    // Rotated within ±58° domain
    const sign = rng() < 0.5 ? -1 : 1;
    angleDeg = rng() < 0.78 ? sign * (16 + rng() * 42) : (rng() - 0.5) * 114;
    sx = 0.72 + rng() * 0.42;
    sy = 0.75 + rng() * 0.38;
    shear = (rng() - 0.5) * 0.22;
    const m = rng();
    morphMode = m < 0.20 ? 'erode1' : m < 0.45 ? 'dilate1' : 'none';
  } else if (u < 0.92) {
    // Wide & shear
    sx = 1.05 + rng() * 0.46;
    sy = 0.76 + rng() * 0.28;
    shear = (rng() - 0.5) * 0.88;
    angleDeg = (rng() - 0.5) * 26;
    const m = rng();
    morphMode = m < 0.38 ? 'dilate2' : m < 0.72 ? 'erode1' : 'none';
  } else {
    // Compound narrow + rotation + shear
    sx = 0.36 + rng() * 0.34;
    sy = 0.78 + rng() * 0.32;
    angleDeg = (rng() - 0.5) * 84;
    shear = (rng() - 0.5) * 0.45;
    morphMode = rng() < 0.45 ? 'dilate1' : 'erode1';
  }

  // 20% parametric vector digits (32% for digit 1 to robustly cover European slanted flags)
  const vecProb = digitLabel === 1 ? 0.32 : 0.20;
  if (rng() < vecProb) {
    const strokeW = 2.4 + rng() * 7.8;
    const clampedRot = Math.max(-54, Math.min(54, angleDeg));
    const canvas96 = renderVectorDigit96(digitLabel, rng, strokeW, sx, sy, clampedRot, shear);
    const prepVec = preprocessGrayscaleTo64x64(canvas96, 96, 96, {
      skipPolarityCheck: true,
      bypassMinStroke: true,
    });
    if (!prepVec.isEmpty) {
      out64.set(prepVec.input64x64, outOffset);
      return;
    }
  }

  upsample28To64(trainAll28, digitIdx * 784, scratchA, 0);
  if (morphMode !== 'none') {
    dilateOrErode64(scratchA, scratchB, 0, morphMode);
    scratchA.set(scratchB);
  }

  const rad = (-angleDeg * Math.PI) / 180;
  const cosA = Math.cos(rad);
  const sinA = Math.sin(rad);
  const cx = 31.5;
  const cy = 31.5;

  for (let y = 0; y < 64; y++) {
    const dy = y - cy;
    for (let x = 0; x < 64; x++) {
      const dx = x - cx;
      const rx = dx * cosA - dy * sinA;
      const ry = dx * sinA + dy * cosA;
      const ux = (rx - shear * ry) / sx + cx;
      const uy = ry / sy + cy;
      scratchB[y * 64 + x] = sampleBilinear64(scratchA, 0, ux, uy);
    }
  }

  const prep = preprocessGrayscaleTo64x64(scratchB, 64, 64, {
    skipPolarityCheck: true,
    bypassMinStroke: true,
  });
  if (!prep.isEmpty) {
    const g = prep.input64x64;
    if (postDilate2) {
      dilateOrErode64(g, out64, outOffset, 'dilate2');
    } else if (rng() < 0.32) {
      // Crisp HTML5-canvas-pen tone mapping so MNIST digits also match canvas pen sharpness
      const low = 0.16 + rng() * 0.10;
      const span = 0.22 + rng() * 0.18;
      const peak = 0.88 + rng() * 0.12;
      for (let i = 0; i < 4096; i++) {
        const t = Math.max(0, Math.min(1, (g[i] - low) / span));
        out64[outOffset + i] = t * t * (3 - 2 * t) * peak;
      }
    } else {
      out64.set(g, outOffset);
    }
  } else {
    out64.set(scratchA, outOffset);
  }
}

/**
 * Generates canvas-preprocessed OOD ("Out of range") scribbles, multi-digit pairs ("10".."99"),
 * flower rosettes, and non-digit shapes.
 */
export function generateOodSample64(
  kind: 'noise' | 'scribble' | 'blind_scribble',
  rng: () => number,
  out: Float32Array,
  outOffset = 0
): void {
  if (kind === 'noise') {
    out.fill(0, outOffset, outOffset + 4096);
    const mode = rng();
    if (mode < 0.45) {
      const density = 0.08 + rng() * 0.50;
      for (let i = 0; i < 4096; i++) {
        if (rng() < density) out[outOffset + i] = 0.35 + 0.65 * rng();
      }
    } else if (mode < 0.8) {
      const horizontal = rng() < 0.5;
      const period = 4 + Math.floor(rng() * 8);
      for (let y = 6; y < 58; y++) {
        for (let x = 6; x < 58; x++) {
          const coord = horizontal ? y : x;
          if (coord % period < 2) out[outOffset + y * 64 + x] = 0.7 + 0.3 * rng();
        }
      }
    } else {
      const count = 4 + Math.floor(rng() * 8);
      for (let b = 0; b < count; b++) {
        const bx = 8 + rng() * 48;
        const by = 8 + rng() * 48;
        const rad = 2.5 + rng() * 5;
        for (let yy = Math.max(0, Math.floor(by - rad)); yy <= Math.min(63, Math.ceil(by + rad)); yy++) {
          for (let xx = Math.max(0, Math.floor(bx - rad)); xx <= Math.min(63, Math.ceil(bx + rad)); xx++) {
            const d2 = (xx - bx) * (xx - bx) + (yy - by) * (yy - by);
            if (d2 <= rad * rad) {
              const v = Math.exp(-d2 / (rad * rad * 0.6));
              if (v > out[outOffset + yy * 64 + xx]) out[outOffset + yy * 64 + xx] = v;
            }
          }
        }
      }
    }
    return;
  }

  const S = 96;
  const canvas = new Float32Array(S * S);
  const strokeW = 1.8 + rng() * 8.6;
  const intensity = 0.78 + rng() * 0.22;
  const softness = 0.18 + rng() * 0.28;

  const drawSeg = (x0: number, y0: number, x1: number, y1: number, width: number) =>
    drawCanvasSeg(canvas, S, x0, y0, x1, y1, width, intensity, softness);

  const drawBezier = (
    p0x: number, p0y: number,
    p1x: number, p1y: number,
    p2x: number, p2y: number,
    width: number
  ) => {
    const segs = 16;
    let px = p0x;
    let py = p0y;
    for (let i = 1; i <= segs; i++) {
      const t = i / segs;
      const mt = 1 - t;
      const nx = mt * mt * p0x + 2 * mt * t * p1x + t * t * p2x;
      const ny = mt * mt * p0y + 2 * mt * t * p1y + t * t * p2y;
      drawSeg(px, py, nx, ny, width);
      px = nx;
      py = ny;
    }
  };

  if (kind === 'blind_scribble') {
    const mode = rng();
    if (mode < 0.35) {
      const a = 2 + Math.floor(rng() * 3);
      const b = a + 1 + Math.floor(rng() * 2);
      const phi = rng() * Math.PI;
      const rx = 18 + rng() * 20;
      const ry = 18 + rng() * 20;
      const rot = rng() * Math.PI;
      const cosR = Math.cos(rot), sinR = Math.sin(rot);
      let prevX = 0, prevY = 0;
      const steps = 100;
      for (let i = 0; i <= steps; i++) {
        const t = (i / steps) * Math.PI * 2;
        const x0 = rx * Math.sin(a * t + phi);
        const y0 = ry * Math.sin(b * t);
        const x = 48 + x0 * cosR - y0 * sinR;
        const y = 48 + x0 * sinR + y0 * cosR;
        if (i > 0) drawSeg(prevX, prevY, x, y, strokeW);
        prevX = x; prevY = y;
      }
    } else if (mode < 0.7) {
      const pts: Array<[number, number]> = [];
      const nPts = 6 + Math.floor(rng() * 4);
      for (let i = 0; i < nPts; i++) pts.push([14 + rng() * 68, 14 + rng() * 68]);
      for (let i = 0; i < nPts; i++) {
        drawSeg(pts[i][0], pts[i][1], pts[(i + 1) % nPts][0], pts[(i + 1) % nPts][1], strokeW);
      }
      drawSeg(pts[0][0], pts[0][1], pts[Math.floor(nPts / 2)][0], pts[Math.floor(nPts / 2)][1], strokeW);
    } else {
      const cx = 48, cy = 48;
      for (const r of [14 + rng() * 6, 28 + rng() * 6]) {
        for (let i = 0; i < 36; i++) {
          const a0 = (i / 36) * Math.PI * 2;
          const a1 = ((i + 1) / 36) * Math.PI * 2;
          drawSeg(cx + r * Math.cos(a0), cy + r * Math.sin(a0), cx + r * Math.cos(a1), cy + r * Math.sin(a1), strokeW);
        }
      }
      drawSeg(18, 18, 78, 78, strokeW);
      drawSeg(78, 18, 18, 78, strokeW);
    }
  } else {
    const style = rng();
    if (style < 0.09) {
      // Multi-digit pair ("10".."99") -> Out of single-digit 0-9 range (Class 10)
      const d1 = rng() < 0.45 ? 1 : Math.floor(rng() * 10);
      const d2 = rng() < 0.45 ? 0 : Math.floor(rng() * 10);
      const subW = Math.max(2.0, strokeW * 0.65);
      const halfCanv = (d: number, shiftX: number, scaleF: number) => {
        const sub = renderVectorDigit96(d, rng, strokeW, 0.72 + rng() * 0.25, 0.78 + rng() * 0.25, (rng() - 0.5) * 18, (rng() - 0.5) * 0.2);
        const yOff = (rng() - 0.5) * 10;
        for (let y = 0; y < S; y++) {
          for (let x = 0; x < S; x++) {
            const sx = (x - shiftX) / scaleF + 48;
            const sy = (y - 48 - yOff) / scaleF + 48;
            if (sx >= 0 && sx < S - 1 && sy >= 0 && sy < S - 1) {
              const v = sub[Math.round(sy) * S + Math.round(sx)];
              if (v > canvas[y * S + x]) canvas[y * S + x] = v;
            }
          }
        }
      };
      void subW;
      halfCanv(d1, 25 + (rng() - 0.5) * 4, 0.46 + rng() * 0.08);
      halfCanv(d2, 69 + (rng() - 0.5) * 4, 0.46 + rng() * 0.08);
    } else if (style < 0.16) {
      // Flower / 4..7-petal rosette with optional center dot
      const petals = 4 + Math.floor(rng() * 4);
      const baseR = 10 + rng() * 8;
      const amp = 16 + rng() * 10;
      const phase = rng() * Math.PI * 2;
      const steps = 96;
      let prevX = 0;
      let prevY = 0;
      for (let i = 0; i <= steps; i++) {
        const t = (i / steps) * Math.PI * 2;
        const r = baseR + amp * Math.abs(Math.sin(0.5 * petals * (t + phase)));
        const x = 48 + r * Math.cos(t);
        const y = 48 + r * Math.sin(t);
        if (i > 0) drawSeg(prevX, prevY, x, y, strokeW);
        prevX = x;
        prevY = y;
      }
      if (rng() < 0.7) {
        const cr = 4 + rng() * 4;
        for (let i = 0; i < 16; i++) {
          const a0 = (i / 16) * Math.PI * 2;
          const a1 = ((i + 1) / 16) * Math.PI * 2;
          drawSeg(48 + cr * Math.cos(a0), 48 + cr * Math.sin(a0), 48 + cr * Math.cos(a1), 48 + cr * Math.sin(a1), strokeW);
        }
      }
    } else if (style < 0.28) {
      // Tangled Bezier squiggles / '&'-like knots (5..9 arcs so never resembling a single digit)
      const arcs = 5 + Math.floor(rng() * 5);
      let px = 18 + rng() * 60;
      let py = 18 + rng() * 60;
      for (let i = 0; i < arcs; i++) {
        drawBezier(px, py, 6 + rng() * 84, 6 + rng() * 84, 12 + rng() * 72, 12 + rng() * 72, strokeW);
        px = 12 + rng() * 72;
        py = 12 + rng() * 72;
      }
    } else if (style < 0.42) {
      // Multi-crossing angular chaos (6..10 segments)
      const pts = 6 + Math.floor(rng() * 5);
      let px = 14 + rng() * 68;
      let py = 14 + rng() * 68;
      for (let i = 0; i < pts; i++) {
        const nx = 12 + rng() * 72;
        const ny = 12 + rng() * 72;
        drawSeg(px, py, nx, ny, strokeW);
        px = nx;
        py = ny;
      }
    } else if (style < 0.56) {
      // Spiral (2.0..4.2 turns)
      const turns = 2.0 + rng() * 2.2;
      const dir = rng() < 0.5 ? 1 : -1;
      const phase = rng() * Math.PI * 2;
      const maxR = 26 + rng() * 12;
      const steps = Math.round(turns * 28);
      let px = 48, py = 48;
      for (let i = 1; i <= steps; i++) {
        const frac = i / steps;
        const ang = phase + dir * frac * turns * Math.PI * 2;
        const rad = 3 + frac * maxR;
        const nx = 48 + rad * Math.cos(ang);
        const ny = 48 + rad * Math.sin(ang);
        drawSeg(px, py, nx, ny, strokeW);
        px = nx; py = ny;
      }
    } else if (style < 0.70) {
      // Multi-cycle zigzag / sine wave (3..6 cycles, any angle)
      const amp = 8 + rng() * 16;
      const freq = 3.0 + rng() * 3.0;
      const rot = rng() * Math.PI * 2;
      const cosR = Math.cos(rot), sinR = Math.sin(rot);
      const isZig = rng() < 0.5;
      let px = 0, py = 0;
      const steps = 48;
      for (let i = 0; i <= steps; i++) {
        const t = i / steps;
        const lx = (t - 0.5) * 72;
        const phase = t * freq * Math.PI * 2;
        const ly = isZig
          ? amp * (2 * Math.abs(2 * ((t * freq) % 1) - 1) - 1)
          : amp * Math.sin(phase);
        const x = 48 + lx * cosR - ly * sinR;
        const y = 48 + lx * sinR + ly * cosR;
        if (i > 0) drawSeg(px, py, x, y, strokeW);
        px = x; py = y;
      }
    } else if (style < 0.86) {
      // Stars, hashtags #, asterisks *, triple-loops, X-boxes
      const pat = rng();
      if (pat < 0.30) {
        const spokes = 3 + Math.floor(rng() * 3);
        const baseA = rng() * Math.PI;
        for (let k = 0; k < spokes; k++) {
          const a = baseA + (k * Math.PI) / spokes;
          const r = 24 + rng() * 14;
          drawSeg(48 - r * Math.cos(a), 48 - r * Math.sin(a), 48 + r * Math.cos(a), 48 + r * Math.sin(a), strokeW);
        }
      } else if (pat < 0.60) {
        const tilt = (rng() - 0.5) * 0.6;
        const cosR = Math.cos(tilt), sinR = Math.sin(tilt);
        const tr = (lx: number, ly: number): [number, number] => [48 + lx * cosR - ly * sinR, 48 + lx * sinR + ly * cosR];
        for (const off of [-14, 14]) {
          const [x0, y0] = tr(-30, off);
          const [x1, y1] = tr(30, off);
          drawSeg(x0, y0, x1, y1, strokeW);
          const [x2, y2] = tr(off, -30);
          const [x3, y3] = tr(off, 30);
          drawSeg(x2, y2, x3, y3, strokeW);
        }
      } else if (pat < 0.82) {
        const r = 32;
        const rot = rng() * Math.PI;
        const pts: Array<[number, number]> = [];
        for (let i = 0; i < 5; i++) {
          const a = rot + (i * 2 * Math.PI) / 5;
          pts.push([48 + r * Math.cos(a), 48 + r * Math.sin(a)]);
        }
        for (let i = 0; i < 5; i++) {
          drawSeg(pts[i][0], pts[i][1], pts[(i + 2) % 5][0], pts[(i + 2) % 5][1], strokeW);
        }
      } else {
        drawSeg(20, 20, 76, 20, strokeW);
        drawSeg(76, 20, 76, 76, strokeW);
        drawSeg(76, 76, 20, 76, strokeW);
        drawSeg(20, 76, 20, 20, strokeW);
        drawSeg(20, 20, 76, 76, strokeW);
        drawSeg(76, 20, 20, 76, strokeW);
      }
    } else {
      // Parallel bars /// or non-digit characters (W, H, E, Ж)
      const sub = rng();
      if (sub < 0.45) {
        const bars = 3 + Math.floor(rng() * 3);
        const a = rng() * Math.PI;
        const dx = Math.cos(a) * 28, dy = Math.sin(a) * 28;
        const nx = -Math.sin(a), ny = Math.cos(a);
        for (let i = 0; i < bars; i++) {
          const shift = (i - (bars - 1) / 2) * (12 + rng() * 5);
          drawSeg(48 + shift * nx - dx, 48 + shift * ny - dy, 48 + shift * nx + dx, 48 + shift * ny + dy, strokeW);
        }
      } else {
        const glyph = Math.floor(rng() * 4);
        if (glyph === 0) {
          const flip = rng() < 0.5 ? 1 : -1;
          const pts: Array<[number, number]> = [
            [18, 48 - flip * 24], [33, 48 + flip * 24], [48, 48 - flip * 16], [63, 48 + flip * 24], [78, 48 - flip * 24],
          ];
          for (let i = 0; i < 4; i++) drawSeg(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], strokeW);
        } else if (glyph === 1) {
          drawSeg(24, 18, 24, 78, strokeW);
          drawSeg(72, 18, 72, 78, strokeW);
          drawSeg(24, 48, 72, 48, strokeW);
        } else if (glyph === 2) {
          drawSeg(28, 18, 28, 78, strokeW);
          drawSeg(28, 18, 72, 18, strokeW);
          drawSeg(28, 48, 64, 48, strokeW);
          drawSeg(28, 78, 72, 78, strokeW);
        } else {
          drawSeg(48, 16, 48, 80, strokeW);
          drawSeg(20, 22, 76, 74, strokeW);
          drawSeg(76, 22, 20, 74, strokeW);
        }
      }
    }
  }

  const prep = preprocessGrayscaleTo64x64(canvas, S, S, {
    skipPolarityCheck: true,
    bypassMinStroke: true,
  });
  if (!prep.isEmpty) {
    if (kind === 'scribble' && rng() < 0.35) {
      // Match 28x28 upsampled MNIST blur on 35% of OOD scribbles so texture distribution matches 0..9
      const buf28 = new Float32Array(784);
      downsample64To28Buf(prep.input64x64, buf28);
      upsample28To64(buf28, 0, out, outOffset);
    } else {
      out.set(prep.input64x64, outOffset);
    }
  } else {
    out.fill(0, outOffset, outOffset + 4096);
  }
}

