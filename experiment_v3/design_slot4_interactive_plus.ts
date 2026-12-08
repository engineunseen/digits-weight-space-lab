import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import {
  CNN_OOD_CLASS,
  createForwardScratch,
  CnnWeightsPayload,
  DecodedCnnWeights,
  decodeCnnWeightsPayload,
  forwardCnnBackbone,
  runCnnInference,
} from '../src/lib/cnn64.ts';
import { preprocessGrayscaleTo64x64, upsample28To64 } from '../src/lib/preprocess64.ts';
import { generateAugmentedDigit64, generateOodSample64, mulberry32 } from '../experiment_v2/distortions64.ts';

function readIdxImages(gzPath: string): Float32Array {
  const buf = zlib.gunzipSync(fs.readFileSync(gzPath));
  const count = buf.readUInt32BE(4);
  const rows = buf.readUInt32BE(8);
  const cols = buf.readUInt32BE(12);
  const data = new Float32Array(count * rows * cols);
  for (let i = 0; i < data.length; i++) data[i] = buf[16 + i] / 255.0;
  return data;
}
function readIdxLabels(gzPath: string): Uint8Array {
  const buf = zlib.gunzipSync(fs.readFileSync(gzPath));
  const count = buf.readUInt32BE(4);
  return new Uint8Array(buf.subarray(8, 8 + count));
}

function splitRTrain(raw: any) {
  const chron = [...raw.samples].sort((a: any, b: any) => a.createdAt.localeCompare(b.createdAt));
  let blkIdx = 1;
  let seen = new Set<number>();
  const cnt: Record<string, number> = {};
  const rTrain: any[] = [];
  for (let i = 0; i < chron.length; i++) {
    const s = chron[i];
    const prev = i > 0 ? chron[i - 1] : null;
    if (prev && prev.trueLabel === 9 && seen.size >= 9 && (s.trueLabel === CNN_OOD_CLASS || s.trueLabel === 0)) {
      blkIdx++; seen = new Set<number>();
    }
    const blk = blkIdx === 1 ? 'b1' : blkIdx === 2 ? 'b2' : blkIdx === 3 ? 'b3' : blkIdx === 4 ? 'b4' : 'manual';
    if (s.trueLabel <= 9) seen.add(s.trueLabel);
    const key = `${blk}-${s.trueLabel}`;
    cnt[key] = (cnt[key] ?? 0) + 1;
    const occ = cnt[key];
    const slotId = `${blk}-${s.trueLabel === 10 ? 'ood' : s.trueLabel}-${occ}`;
    if (blk !== 'manual' && ((s.trueLabel === 10 && blkIdx <= 2 && occ === 1) || (s.trueLabel !== 10 && occ <= 2))) {
      rTrain.push({ slotId, block: blk, variant: occ, trueLabel: s.trueLabel, x64: Float32Array.from(s.input64x64) });
    }
  }
  return rTrain;
}

function makeSyntheticCanvas(drawFn: (buf: Float32Array, W: number) => void): Float32Array {
  const W = 280;
  const buf = new Float32Array(W * W);
  drawFn(buf, W);
  return preprocessGrayscaleTo64x64(buf, W, W, { skipPolarityCheck: true }).input64x64;
}

function drawSeg(
  buf: Float32Array,
  W: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  r: number,
  val: number,
  dashed = false,
  dashLen = 14,
  gapLen = 12
) {
  const dx = x1 - x0;
  const dy = y1 - y0;
  const len = Math.hypot(dx, dy);
  const steps = Math.max(1, Math.ceil(len * 2));
  const period = dashLen + gapLen;
  for (let s = 0; s <= steps; s++) {
    const t = s / steps;
    const d = t * len;
    if (dashed && (d % period) > dashLen) continue;
    const cx = x0 + dx * t;
    const cy = y0 + dy * t;
    const minX = Math.max(0, Math.floor(cx - r));
    const maxX = Math.min(W - 1, Math.ceil(cx + r));
    const minY = Math.max(0, Math.floor(cy - r));
    const maxY = Math.min(W - 1, Math.ceil(cy + r));
    for (let y = minY; y <= maxY; y++) {
      for (let x = minX; x <= maxX; x++) {
        if ((x - cx) ** 2 + (y - cy) ** 2 <= r * r) {
          buf[y * W + x] = Math.max(buf[y * W + x], val);
        }
      }
    }
  }
}

function drawDot(buf: Float32Array, W: number, cx: number, cy: number, r: number, val = 1.0) {
  drawSeg(buf, W, cx, cy, cx + 0.01, cy + 0.01, r, val, false);
}

function drawPostalThin(buf: Float32Array, W: number, val = 0.55, r = 2.4, dashLen = 12, gapLen = 14) {
  const xL = 78, xR = 202, yT = 30, yM = 140, yB = 250;
  drawSeg(buf, W, xL, yT, xR, yT, r, val, true, dashLen, gapLen);
  drawSeg(buf, W, xL, yM, xR, yM, r, val, true, dashLen, gapLen);
  drawSeg(buf, W, xL, yB, xR, yB, r, val, true, dashLen, gapLen);
  drawSeg(buf, W, xL, yT, xL, yB, r, val, true, dashLen, gapLen);
  drawSeg(buf, W, xR, yT, xR, yB, r, val, true, dashLen, gapLen);
  drawSeg(buf, W, xR, yT, xL, yM, r, val, true, dashLen - 2, gapLen + 2);
  drawSeg(buf, W, xR, yM, xL, yB, r, val, true, dashLen - 2, gapLen + 2);
}

function buildProbes() {
  return [
    { name: 'TopBarOnly_thinBox', expected: 10, x: makeSyntheticCanvas((b, W) => { drawPostalThin(b, W, 0.55, 2.3); drawSeg(b, W, 78, 30, 202, 30, 8.0, 1.0); }) },
    { name: 'TopBarOnly_thinBright', expected: 10, x: makeSyntheticCanvas((b, W) => { drawPostalThin(b, W, 1.0, 2.2, 10, 16); drawSeg(b, W, 78, 30, 202, 30, 7.5, 1.0); }) },
    { name: 'TopBarOnly_sparse', expected: 10, x: makeSyntheticCanvas((b, W) => { drawPostalThin(b, W, 0.35, 2.0, 9, 18); drawSeg(b, W, 78, 30, 202, 30, 8.5, 1.0); }) },
    { name: 'TopBarOnly_bare', expected: 10, x: makeSyntheticCanvas((b, W) => { drawSeg(b, W, 78, 30, 202, 30, 8.5, 1.0); }) },
    { name: 'Dashed2_faintBg', expected: 2, x: makeSyntheticCanvas((b, W) => { drawPostalThin(b, W, 0.55, 2.4); const r = 8.0; drawSeg(b, W, 78, 30, 202, 30, r, 1.0); drawSeg(b, W, 202, 30, 202, 140, r, 1.0); drawSeg(b, W, 202, 140, 78, 250, r, 1.0); drawSeg(b, W, 78, 250, 202, 250, r, 1.0); }) },
    { name: 'Dashed2_brightThinBg', expected: 2, x: makeSyntheticCanvas((b, W) => { drawPostalThin(b, W, 1.0, 2.2, 11, 16); const r = 9.5; drawSeg(b, W, 78, 30, 202, 30, r, 1.0); drawSeg(b, W, 202, 30, 202, 140, r, 1.0); drawSeg(b, W, 202, 140, 78, 250, r, 1.0); drawSeg(b, W, 78, 250, 202, 250, r, 1.0); }) },
    { name: 'Dashed2_veryThick', expected: 2, x: makeSyntheticCanvas((b, W) => { drawPostalThin(b, W, 1.0, 3.0); const r = 12.5; drawSeg(b, W, 78, 30, 202, 30, r, 1.0); drawSeg(b, W, 202, 30, 202, 140, r, 1.0); drawSeg(b, W, 202, 140, 78, 250, r, 1.0); drawSeg(b, W, 78, 250, 202, 250, r, 1.0); }) },
    { name: 'Dashed2_superThick', expected: 2, x: makeSyntheticCanvas((b, W) => { drawPostalThin(b, W, 1.0, 3.2); const r = 16.0; drawSeg(b, W, 78, 30, 202, 30, r, 1.0); drawSeg(b, W, 202, 30, 202, 140, r, 1.0); drawSeg(b, W, 202, 140, 78, 250, r, 1.0); drawSeg(b, W, 78, 250, 202, 250, r, 1.0); }) },
    { name: 'Thick0_faintBg', expected: 0, x: makeSyntheticCanvas((b, W) => { drawPostalThin(b, W, 0.55, 2.5); const r = 9.0; drawSeg(b, W, 78, 30, 202, 30, r, 1.0); drawSeg(b, W, 202, 30, 202, 250, r, 1.0); drawSeg(b, W, 78, 250, 202, 250, r, 1.0); drawSeg(b, W, 78, 30, 78, 250, r, 1.0); }) },
    { name: 'Thick0_brightBg', expected: 0, x: makeSyntheticCanvas((b, W) => { drawPostalThin(b, W, 1.0, 3.2, 16, 12); const r = 9.0; drawSeg(b, W, 78, 30, 202, 30, r, 1.0); drawSeg(b, W, 202, 30, 202, 250, r, 1.0); drawSeg(b, W, 78, 250, 202, 250, r, 1.0); drawSeg(b, W, 78, 30, 78, 250, r, 1.0); }) },
    { name: 'Dashed7_faintA', expected: 7, x: makeSyntheticCanvas((b, W) => { drawPostalThin(b, W, 0.55, 2.4); const r = 7.5; drawSeg(b, W, 78, 30, 202, 30, r, 1.0); drawSeg(b, W, 202, 30, 78, 140, r, 1.0); drawSeg(b, W, 78, 140, 78, 250, r, 1.0); }) },
    { name: 'Dashed7_brightThinA', expected: 7, x: makeSyntheticCanvas((b, W) => { drawPostalThin(b, W, 1.0, 2.4, 11, 15); const r = 7.5; drawSeg(b, W, 78, 30, 202, 30, r, 1.0); drawSeg(b, W, 202, 30, 78, 140, r, 1.0); drawSeg(b, W, 78, 140, 78, 250, r, 1.0); }) },
    { name: 'Dashed7_shiftX', expected: 7, x: makeSyntheticCanvas((b, W) => { drawPostalThin(b, W, 0.55, 2.4); const r = 7.5; drawSeg(b, W, 78, 30, 202, 30, r, 1.0); drawSeg(b, W, 202, 30, 73, 144, r, 1.0); drawSeg(b, W, 78, 140, 78, 250, r, 1.0); }) },
    { name: 'Dashed7_shiftX2', expected: 7, x: makeSyntheticCanvas((b, W) => { drawPostalThin(b, W, 1.0, 3.0); const r = 7.5; drawSeg(b, W, 75, 30, 205, 30, r, 1.0); drawSeg(b, W, 205, 30, 72, 142, r, 1.0); drawSeg(b, W, 75, 140, 75, 250, r, 1.0); }) },
    { name: 'Dashed1_faint', expected: 1, x: makeSyntheticCanvas((b, W) => { drawPostalThin(b, W, 0.55, 2.4); const r = 8.0; drawSeg(b, W, 78, 140, 202, 30, r, 1.0); drawSeg(b, W, 202, 30, 202, 250, r, 1.0); }) },
    { name: 'Dashed1_brightThin', expected: 1, x: makeSyntheticCanvas((b, W) => { drawPostalThin(b, W, 1.0, 2.8, 13, 13); const r = 7.5; drawSeg(b, W, 78, 140, 202, 30, r, 1.0); drawSeg(b, W, 202, 30, 202, 250, r, 1.0); }) },
    { name: 'Dashed5_faint', expected: 5, x: makeSyntheticCanvas((b, W) => { drawPostalThin(b, W, 0.55, 2.4); const r = 8.0; drawSeg(b, W, 78, 30, 202, 30, r, 1.0); drawSeg(b, W, 78, 30, 78, 140, r, 1.0); drawSeg(b, W, 78, 140, 202, 140, r, 1.0); drawSeg(b, W, 202, 140, 202, 250, r, 1.0); drawSeg(b, W, 78, 250, 202, 250, r, 1.0); }) },
    { name: 'Bare6_angular', expected: 6, x: makeSyntheticCanvas((b, W) => { const r = 7.5; drawSeg(b, W, 195, 35, 85, 140, r, 1.0); drawSeg(b, W, 85, 140, 195, 140, r, 1.0); drawSeg(b, W, 195, 140, 195, 245, r, 1.0); drawSeg(b, W, 85, 245, 195, 245, r, 1.0); drawSeg(b, W, 85, 140, 85, 245, r, 1.0); }) },
    { name: 'Bare6_boxy', expected: 6, x: makeSyntheticCanvas((b, W) => { const r = 8.0; drawSeg(b, W, 80, 35, 195, 35, r, 1.0); drawSeg(b, W, 80, 35, 80, 245, r, 1.0); drawSeg(b, W, 80, 140, 195, 140, r, 1.0); drawSeg(b, W, 195, 140, 195, 245, r, 1.0); drawSeg(b, W, 80, 245, 195, 245, r, 1.0); }) },
    { name: 'Bare3_thin', expected: 3, x: makeSyntheticCanvas((b, W) => { const r = 2.8; drawSeg(b, W, 85, 35, 195, 35, r, 1.0); drawSeg(b, W, 195, 35, 95, 138, r, 1.0); drawSeg(b, W, 95, 138, 195, 138, r, 1.0); drawSeg(b, W, 195, 138, 90, 245, r, 1.0); }) },
    { name: 'Bare3_wide', expected: 3, x: makeSyntheticCanvas((b, W) => { const r = 7.5; drawSeg(b, W, 80, 42, 198, 42, r, 1.0); drawSeg(b, W, 198, 42, 84, 140, r, 1.0); drawSeg(b, W, 84, 140, 198, 140, r, 1.0); drawSeg(b, W, 198, 140, 82, 242, r, 1.0); }) },
    { name: 'LetterP_OOD', expected: 10, x: makeSyntheticCanvas((b, W) => { drawPostalThin(b, W, 1.0, 3.2); const r = 9.0; drawSeg(b, W, 78, 30, 202, 30, r, 1.0); drawSeg(b, W, 202, 30, 202, 140, r, 1.0); drawSeg(b, W, 78, 140, 202, 140, r, 1.0); drawSeg(b, W, 78, 30, 78, 250, r, 1.0); }) },
    { name: '4_with_4dots', expected: 4, x: makeSyntheticCanvas((b, W) => { drawPostalThin(b, W, 0.55, 2.4); const r = 8.0; drawSeg(b, W, 78, 30, 78, 140, r, 1.0); drawSeg(b, W, 78, 140, 202, 140, r, 1.0); drawSeg(b, W, 202, 30, 202, 250, r, 1.0); drawDot(b, W, 40, 50, 7); drawDot(b, W, 240, 50, 7); drawDot(b, W, 40, 230, 7); drawDot(b, W, 240, 230, 7); }) },
  ];
}

function computeAllLogits(headW: Float32Array, headb: Float32Array, H: Float32Array, n: number): Float32Array {
  const L = new Float32Array(n * 11);
  for (let i = 0; i < n; i++) {
    const hOff = i * 96;
    const lOff = i * 11;
    for (let k = 0; k < 11; k++) {
      let s = headb[k];
      const row = k * 96;
      for (let j = 0; j < 96; j++) s += H[hOff + j] * headW[row + j];
      L[lOff + k] = s;
    }
  }
  return L;
}

interface CachedTop2 {
  L: Float32Array;
  Y: Uint8Array;
  H: Float32Array;
  bestK: Uint8Array;
  bestL: Float32Array;
  secK: Uint8Array;
  secL: Float32Array;
  n: number;
  correct: number;
}

function buildCache(L: Float32Array, H: Float32Array, Y: Uint8Array, n: number): CachedTop2 {
  const bestK = new Uint8Array(n);
  const bestL = new Float32Array(n);
  const secK = new Uint8Array(n);
  const secL = new Float32Array(n);
  let correct = 0;
  for (let i = 0; i < n; i++) {
    const off = i * 11;
    let bK = 0, bL = -Infinity, sK = 0, sL = -Infinity;
    for (let k = 0; k < 11; k++) {
      const v = L[off + k];
      if (v > bL) {
        sL = bL; sK = bK;
        bL = v; bK = k;
      } else if (v > sL) {
        sL = v; sK = k;
      }
    }
    bestK[i] = bK; bestL[i] = bL;
    secK[i] = sK; secL[i] = sL;
    if (bK === Y[i]) correct++;
  }
  return { L, Y, H, bestK, bestL, secK, secL, n, correct };
}

function evalCachedRange(c: CachedTop2, start: number, count: number, kEdit: number, jEdit: number, dw: number): number {
  let ok = 0;
  const { L, Y, H, bestK, bestL, secK, secL } = c;
  for (let i = start; i < start + count; i++) {
    const h = H[i * 96 + jEdit];
    if (h === 0) {
      if (bestK[i] === Y[i]) ok++;
      continue;
    }
    const newLk = L[i * 11 + kEdit] + h * dw;
    let pred = bestK[i];
    if (kEdit === pred) {
      if (newLk < secL[i]) pred = secK[i];
    } else {
      if (newLk > bestL[i]) pred = kEdit;
    }
    if (pred === Y[i]) ok++;
  }
  return ok;
}

function applyCacheUpdate(c: CachedTop2, kEdit: number, jEdit: number, dw: number) {
  const { L, Y, H, bestK, bestL, secK, secL, n } = c;
  let correct = 0;
  for (let i = 0; i < n; i++) {
    const off = i * 11;
    L[off + kEdit] += H[i * 96 + jEdit] * dw;
    let bK = 0, bL = -Infinity, sK = 0, sL = -Infinity;
    for (let k = 0; k < 11; k++) {
      const v = L[off + k];
      if (v > bL) {
        sL = bL; sK = bK;
        bL = v; bK = k;
      } else if (v > sL) {
        sL = v; sK = k;
      }
    }
    bestK[i] = bK; bestL[i] = bL;
    secK[i] = sK; secL[i] = sL;
    if (bK === Y[i]) correct++;
  }
  c.correct = correct;
}

export const INTERACTIVE_ROUND2_PLUS_EDITS: Array<{ k: number; j: number; dw: number; desc: string }> = [
  // 1. Disarm false Class-0 swallowers over dashed 2 / bare 6 while lifting clean MNIST val5k
  { k: 0, j: 62, dw: -0.18, desc: 'Trim over-boosted w0[62] (0.63->0.45) swallowing dashed 2 & bare 6 into Class 0' },
  { k: 0, j: 65, dw: -0.18, desc: 'Dampen w0[65] (0.05->-0.13) on grid-edge neuron to aid OOD & dashed-6 separation' },
  { k: 0, j: 17, dw: -0.18, desc: 'Suppress Class-0 diagonal leak j17 (-0.17->-0.35)' },

  // 2. Unlock boxy & bare angular postal 6 (fixes Bare6_boxy, Bare6_angular, and R_train Class 6)
  { k: 6, j: 65, dw: +0.36, desc: 'Boost lower-loop/box neuron j65 on Class 6 (-0.05->+0.31)' },
  { k: 6, j: 84, dw: +0.48, desc: 'Unlock bare angular postal-6 on j84 (fixes Bare6_angular 5->6)' },
  { k: 6, j: 17, dw: -0.18, desc: 'Gate Class 6 off upper-diagonal/1 bar j17 (-0.24->-0.42)' },
  { k: 6, j: 28, dw: -0.18, desc: 'Trim Class-6 interference j28 (+0.20->+0.02)' },

  // 3. Rescue R_train digits 1, 2, 3, 5, 7, 9 without touching w7[61] (LetterP_OOD protector)
  { k: 1, j: 17, dw: +0.12, desc: 'Further lift slanted postal-1 neuron j17 (+0.21->+0.33)' },
  { k: 2, j: 61, dw: +0.12, desc: 'Lift dashed-horizontal/zig neuron j61 on Class 2 (+0.05->+0.17)' },
  { k: 3, j: 41, dw: +0.12, desc: 'Ease Class-3 penalty on j41 (-0.07->+0.05)' },
  { k: 3, j: 35, dw: -0.18, desc: 'Suppress Class 3 on OOD-detector j35 (-0.09->-0.27)' },
  { k: 3, j: 84, dw: -0.18, desc: 'Reduce Class 3 on closed-loop j84 (-0.11->-0.29)' },
  { k: 4, j: 15, dw: -0.30, desc: 'Inhibit Class 4 on upper-bar OOD neuron j15 (helps Letter P & Replay OOD)' },
  { k: 5, j: 17, dw: +0.12, desc: 'Lift postal-5 corner neuron j17 (+0.03->+0.15)' },
  { k: 5, j: 71, dw: +0.12, desc: 'Lift postal-5 lower curve j71 (+0.21->+0.33)' },
  { k: 7, j: 21, dw: +0.18, desc: 'Lift Class-7 stem neuron j21 (-0.30->-0.12) instead of j61' },
  { k: 8, j: 41, dw: -0.12, desc: 'Suppress Class 8 on OOD-selective neuron j41 (-0.05->-0.17)' },
  { k: 9, j: 46, dw: +0.18, desc: 'Boost postal-9 loop+stem neuron j46 (+0.34->+0.52)' },
  { k: 9, j: 48, dw: +0.12, desc: 'Boost postal-9 top-hook neuron j48 (-0.01->+0.11)' },
  { k: 9, j: 72, dw: -0.30, desc: 'Suppress Class-9 bleed on j72 (+0.08->-0.22) preserving clean MNIST 4/9' },
  { k: 9, j: 88, dw: -0.12, desc: 'Trim Class-9 bleed on j88 (-0.05->-0.17)' },

  // 4. Restore Class-10 OOD gatekeepers cleanly (Replay OOD 83.1% -> 90.9%, LetterP_OOD -> 10)
  { k: 10, j: 15, dw: +0.12, desc: 'Restore OOD detector j15 (-0.05->+0.07)' },
  { k: 10, j: 75, dw: +0.12, desc: 'Restore OOD detector j75 (-0.06->+0.06)' },
  { k: 10, j: 87, dw: +0.18, desc: 'Restore OOD detector j87 (-0.02->+0.16)' },
];

function verifyCandidate() {
  const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
  const baseW = decodeCnnWeightsPayload(JSON.parse(fs.readFileSync(path.join(root, 'public/weights/v3_reference_cnn.json'), 'utf-8')) as CnnWeightsPayload);
  const s3W = decodeCnnWeightsPayload(JSON.parse(fs.readFileSync(path.join(root, 'public/weights/v3_r_llm_interactive.json'), 'utf-8')) as CnnWeightsPayload);
  const rawR = JSON.parse(fs.readFileSync(path.join(root, 'data/repair_set_R.json'), 'utf-8'));
  const rTrain = splitRTrain(rawR);

  const sc = createForwardScratch(baseW.c1Channels, baseW.c2Channels, baseW.c3Channels);
  const tmp = new Float32Array(96);
  const rTrainH = new Float32Array(rTrain.length * 96);
  const rTrainY = new Uint8Array(rTrain.length);
  for (let i = 0; i < rTrain.length; i++) {
    forwardCnnBackbone(rTrain[i].x64, 0, baseW, sc, tmp);
    rTrainH.set(tmp, i * 96);
    rTrainY[i] = rTrain[i].trueLabel;
  }

  const probes = buildProbes();
  const probeH = new Float32Array(probes.length * 96);
  const probeY = new Uint8Array(probes.length);
  for (let i = 0; i < probes.length; i++) {
    forwardCnnBackbone(probes[i].x, 0, baseW, sc, tmp);
    probeH.set(tmp, i * 96);
    probeY[i] = probes[i].expected;
  }

  const rawDir = path.join(root, 'data/raw');
  const trainAll28 = readIdxImages(path.join(rawDir, 'train-images-idx3-ubyte.gz'));
  const trainAllY = readIdxLabels(path.join(rawDir, 'train-labels-idx1-ubyte.gz'));
  const rngSplit = mulberry32(42);
  const perm = new Int32Array(60000);
  for (let i = 0; i < 60000; i++) perm[i] = i;
  for (let i = 59999; i > 0; i--) {
    const j = Math.floor(rngSplit() * (i + 1));
    const t = perm[i]; perm[i] = perm[j]; perm[j] = t;
  }
  const train55k = perm.slice(0, 55000);
  const val5k = perm.slice(55000, 60000);

  const valX = new Float32Array(5000 * 4096);
  const valY = new Uint8Array(5000);
  for (let i = 0; i < 5000; i++) {
    upsample28To64(trainAll28, val5k[i] * 784, valX, i * 4096);
    valY[i] = trainAllY[val5k[i]];
  }
  const valH = new Float32Array(5000 * 96);
  for (let i = 0; i < 5000; i++) {
    forwardCnnBackbone(valX, i * 4096, baseW, sc, tmp);
    valH.set(tmp, i * 96);
  }

  const rngReplay = mulberry32(0);
  const rOrder = new Int32Array(55000);
  for (let i = 0; i < 55000; i++) rOrder[i] = i;
  for (let i = 54999; i > 0; i--) {
    const j = Math.floor(rngReplay() * (i + 1));
    const t = rOrder[i]; rOrder[i] = rOrder[j]; rOrder[j] = t;
  }
  const repX = new Float32Array(1850 * 4096);
  const repY = new Uint8Array(1850);
  const sA = new Float32Array(4096), sB = new Float32Array(4096);
  for (let i = 0; i < 1500; i++) {
    const idx = train55k[rOrder[i]];
    if (i < 600) upsample28To64(trainAll28, idx * 784, repX, i * 4096);
    else generateAugmentedDigit64(trainAll28, idx, trainAllY[idx], rngReplay, repX, i * 4096, sA, sB);
    repY[i] = trainAllY[idx];
  }
  const rngOod = mulberry32(8881);
  for (let i = 0; i < 350; i++) {
    generateOodSample64(i < 280 ? 'scribble' : 'noise', rngOod, repX, (1500 + i) * 4096);
    repY[1500 + i] = CNN_OOD_CLASS;
  }
  const repH = new Float32Array(1850 * 96);
  for (let i = 0; i < 1850; i++) {
    forwardCnnBackbone(repX, i * 4096, baseW, sc, tmp);
    repH.set(tmp, i * 96);
  }

  const w = new Float32Array(s3W.headW);
  const b = new Float32Array(s3W.headb);
  for (const e of INTERACTIVE_ROUND2_PLUS_EDITS) w[e.k * 96 + e.j] += e.dw;

  const rt = buildCache(computeAllLogits(w, b, rTrainH, rTrain.length), rTrainH, rTrainY, rTrain.length).correct;
  const vl = buildCache(computeAllLogits(w, b, valH, 5000), valH, valY, 5000).correct;
  const cRep = buildCache(computeAllLogits(w, b, repH, 1850), repH, repY, 1850);
  const rd = evalCachedRange(cRep, 0, 1500, 0, 0, 0);
  const ro = evalCachedRange(cRep, 1500, 350, 0, 0, 0);
  const pb = buildCache(computeAllLogits(w, b, probeH, probes.length), probeH, probeY, probes.length).correct;

  let diffBase = 0;
  for (let i = 0; i < w.length; i++) if (Math.abs(w[i] - baseW.headW[i]) > 1e-6) diffBase++;
  console.log(`ROUND 2 PLUS FINAL (${INTERACTIVE_ROUND2_PLUS_EDITS.length} edits vs Slot 3, diffVsBase=${diffBase}):`);
  console.log(`  R_train=${rt}/82 (${(rt/82*100).toFixed(1)}%), val5k=${(vl/50).toFixed(2)}%, repDig=${(rd/15).toFixed(2)}%, repOOD=${(ro/3.5).toFixed(1)}%, probes=${pb}/${probes.length}`);
}

const isDirectRun = process.argv[1] && path.resolve(process.argv[1]) === path.resolve(new URL(import.meta.url).pathname);
if (isDirectRun) verifyCandidate();
