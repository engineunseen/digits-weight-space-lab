import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import zlib from 'node:zlib';
import crypto from 'node:crypto';
import {
  applyDistortion28x28,
  DISTORTION_FAMILIES,
  DistortionFamily,
  generateOodNoiseSet,
  generateOodScribbleSet,
  mulberry32,
} from './distortions.ts';
import { decodeWeightsPayload, DecodedWeights, WeightsPayload } from '../src/lib/mlp.ts';

const SEED = 42;
const INPUT_DIM = 784;
const HIDDEN_DIM = 64;
const NUM_CLASSES = 10;
const TRAIN_COUNT = 55000;
const VAL_COUNT = 5000;

interface SparseImage {
  idx: Uint16Array;
  val: Float32Array;
}

function toSparse(data: Float32Array, offset: number): SparseImage {
  let count = 0;
  for (let i = 0; i < INPUT_DIM; i++) {
    if (data[offset + i] > 0) count++;
  }
  const idx = new Uint16Array(count);
  const val = new Float32Array(count);
  let p = 0;
  for (let i = 0; i < INPUT_DIM; i++) {
    const v = data[offset + i];
    if (v > 0) {
      idx[p] = i;
      val[p] = v;
      p++;
    }
  }
  return { idx, val };
}

function readIdxImages(gzPath: string): { count: number; data: Float32Array } {
  const buf = zlib.gunzipSync(fs.readFileSync(gzPath));
  const magic = buf.readUInt32BE(0);
  if (magic !== 2051) throw new Error(`Invalid image magic ${magic}`);
  const count = buf.readUInt32BE(4);
  const rows = buf.readUInt32BE(8);
  const cols = buf.readUInt32BE(12);
  const pixels = count * rows * cols;
  const data = new Float32Array(pixels);
  for (let i = 0; i < pixels; i++) data[i] = buf[16 + i] / 255.0;
  return { count, data };
}

function readIdxLabels(gzPath: string): Uint8Array {
  const buf = zlib.gunzipSync(fs.readFileSync(gzPath));
  const magic = buf.readUInt32BE(0);
  if (magic !== 2049) throw new Error(`Invalid label magic ${magic}`);
  const count = buf.readUInt32BE(4);
  return new Uint8Array(buf.subarray(8, 8 + count));
}

function wilsonCI(correct: number, total: number, z = 1.959963984540054): [number, number] {
  if (total === 0) return [0, 0];
  const p = correct / total;
  const z2 = z * z;
  const denom = 1 + z2 / total;
  const center = (p + z2 / (2 * total)) / denom;
  const margin = (z * Math.sqrt((p * (1 - p)) / total + z2 / (4 * total * total))) / denom;
  return [Math.max(0, center - margin), Math.min(1, center + margin)];
}

/** Exact two-sided binomial p-value for McNemar discordant pairs (b, c). */
function mcnemarExactP(b: number, c: number): number {
  const n = b + c;
  if (n === 0) return 1.0;
  const k = Math.min(b, c);
  // Compute sum_{i=0..k} C(n, i) * 0.5^n in log space to avoid overflow
  const logFact = new Float64Array(n + 1);
  for (let i = 1; i <= n; i++) logFact[i] = logFact[i - 1] + Math.log(i);
  const logHalfN = -n * Math.LN2;
  let pOneSide = 0;
  for (let i = 0; i <= k; i++) {
    const logP = logFact[n] - logFact[i] - logFact[n - i] + logHalfN;
    pOneSide += Math.exp(logP);
  }
  return Math.min(1.0, 2.0 * pOneSide);
}

interface EvalReport {
  n: number;
  correct: number;
  accuracy: number;
  wilson95: [number, number];
  loss: number;
  errorMeanConfidence: number;
  flipsFixed?: number;
  flipsBroken?: number;
  mcnemarP?: number;
  correctMask?: Uint8Array;
}

function evaluateModel(
  w: { W1: Float32Array; b1: Float32Array; W2: Float32Array; b2: Float32Array; hiddenDim?: number },
  x: Float32Array,
  y: Uint8Array,
  baselineMask?: Uint8Array,
  keepMask = false
): EvalReport {
  const hDim = w.hiddenDim ?? HIDDEN_DIM;
  const n = y.length;
  const h = new Float32Array(hDim);
  const logits = new Float64Array(NUM_CLASSES);
  const mask = keepMask || baselineMask ? new Uint8Array(n) : undefined;
  let correct = 0;
  let totalLoss = 0;
  let errorConfSum = 0;
  let errorCount = 0;
  let fixed = 0;
  let broken = 0;

  // Transpose W1 [hDim, 784] -> W1T [784, hDim] once
  const W1T = new Float32Array(INPUT_DIM * hDim);
  for (let j = 0; j < hDim; j++) {
    for (let i = 0; i < INPUT_DIM; i++) {
      W1T[i * hDim + j] = w.W1[j * INPUT_DIM + i];
    }
  }

  for (let idx = 0; idx < n; idx++) {
    const off = idx * INPUT_DIM;
    const label = y[idx];

    h.set(w.b1);
    for (let i = 0; i < INPUT_DIM; i++) {
      const xi = x[off + i];
      if (xi !== 0) {
        const base = i * hDim;
        for (let j = 0; j < hDim; j++) {
          h[j] += xi * W1T[base + j];
        }
      }
    }
    for (let j = 0; j < hDim; j++) {
      if (h[j] < 0) h[j] = 0;
    }

    let maxL = -Infinity;
    for (let k = 0; k < NUM_CLASSES; k++) {
      let s = w.b2[k];
      const row = k * hDim;
      for (let j = 0; j < hDim; j++) {
        const hj = h[j];
        if (hj !== 0) s += hj * w.W2[row + j];
      }
      logits[k] = s;
      if (s > maxL) maxL = s;
    }

    let sumExp = 0;
    let pred = 0;
    let bestL = -Infinity;
    for (let k = 0; k < NUM_CLASSES; k++) {
      sumExp += Math.exp(logits[k] - maxL);
      if (logits[k] > bestL) {
        bestL = logits[k];
        pred = k;
      }
    }
    const logZ = maxL + Math.log(sumExp);
    totalLoss += logZ - logits[label];
    const conf = Math.exp(bestL - logZ);

    const ok = pred === label ? 1 : 0;
    if (ok) correct++;
    else {
      errorConfSum += conf;
      errorCount++;
    }
    if (mask) mask[idx] = ok;
    if (baselineMask) {
      if (baselineMask[idx] === 0 && ok === 1) fixed++;
      else if (baselineMask[idx] === 1 && ok === 0) broken++;
    }
  }

  const out: EvalReport = {
    n,
    correct,
    accuracy: correct / n,
    wilson95: wilsonCI(correct, n),
    loss: totalLoss / n,
    errorMeanConfidence: errorCount > 0 ? errorConfSum / errorCount : 0,
  };
  if (keepMask && mask) out.correctMask = mask;
  if (baselineMask) {
    out.flipsFixed = fixed;
    out.flipsBroken = broken;
    out.mcnemarP = mcnemarExactP(fixed, broken);
  }
  return out;
}

function evaluateSparseModel(
  w: { W1: Float32Array; b1: Float32Array; W2: Float32Array; b2: Float32Array; hiddenDim?: number },
  sparseX: SparseImage[],
  y: Uint8Array,
  baselineMask?: Uint8Array,
  keepMask = false
): EvalReport {
  const hDim = w.hiddenDim ?? HIDDEN_DIM;
  const n = y.length;
  const h = new Float32Array(hDim);
  const logits = new Float64Array(NUM_CLASSES);
  const mask = keepMask || baselineMask ? new Uint8Array(n) : undefined;
  let correct = 0;
  let totalLoss = 0;
  let errorConfSum = 0;
  let errorCount = 0;
  let fixed = 0;
  let broken = 0;

  const W1T = new Float32Array(INPUT_DIM * hDim);
  for (let j = 0; j < hDim; j++) {
    for (let i = 0; i < INPUT_DIM; i++) {
      W1T[i * hDim + j] = w.W1[j * INPUT_DIM + i];
    }
  }

  for (let idx = 0; idx < n; idx++) {
    const sp = sparseX[idx];
    const label = y[idx];

    h.set(w.b1);
    const nnz = sp.idx.length;
    for (let p = 0; p < nnz; p++) {
      const xi = sp.val[p];
      const base = sp.idx[p] * hDim;
      for (let j = 0; j < hDim; j++) {
        h[j] += xi * W1T[base + j];
      }
    }
    for (let j = 0; j < hDim; j++) {
      if (h[j] < 0) h[j] = 0;
    }

    let maxL = -Infinity;
    for (let k = 0; k < NUM_CLASSES; k++) {
      let s = w.b2[k];
      const row = k * hDim;
      for (let j = 0; j < hDim; j++) {
        const hj = h[j];
        if (hj !== 0) s += hj * w.W2[row + j];
      }
      logits[k] = s;
      if (s > maxL) maxL = s;
    }

    let sumExp = 0;
    let pred = 0;
    let bestL = -Infinity;
    for (let k = 0; k < NUM_CLASSES; k++) {
      sumExp += Math.exp(logits[k] - maxL);
      if (logits[k] > bestL) {
        bestL = logits[k];
        pred = k;
      }
    }
    const logZ = maxL + Math.log(sumExp);
    totalLoss += logZ - logits[label];
    const conf = Math.exp(bestL - logZ);

    const ok = pred === label ? 1 : 0;
    if (ok) correct++;
    else {
      errorConfSum += conf;
      errorCount++;
    }
    if (mask) mask[idx] = ok;
    if (baselineMask) {
      if (baselineMask[idx] === 0 && ok === 1) fixed++;
      else if (baselineMask[idx] === 1 && ok === 0) broken++;
    }
  }

  const out: EvalReport = {
    n,
    correct,
    accuracy: correct / n,
    wilson95: wilsonCI(correct, n),
    loss: totalLoss / n,
    errorMeanConfidence: errorCount > 0 ? errorConfSum / errorCount : 0,
  };
  if (keepMask && mask) out.correctMask = mask;
  if (baselineMask) {
    out.flipsFixed = fixed;
    out.flipsBroken = broken;
    out.mcnemarP = mcnemarExactP(fixed, broken);
  }
  return out;
}

function evaluateHeadFromHidden(
  head: { W2: Float32Array; b2: Float32Array },
  hiddenH: Float32Array,
  y: Uint8Array,
  baselineMask?: Uint8Array,
  keepMask = false
): EvalReport {
  const n = y.length;
  const logits = new Float64Array(NUM_CLASSES);
  const mask = keepMask || baselineMask ? new Uint8Array(n) : undefined;
  let correct = 0;
  let totalLoss = 0;
  let errorConfSum = 0;
  let errorCount = 0;
  let fixed = 0;
  let broken = 0;

  for (let idx = 0; idx < n; idx++) {
    const hOff = idx * HIDDEN_DIM;
    const label = y[idx];

    let maxL = -Infinity;
    for (let k = 0; k < NUM_CLASSES; k++) {
      let s = head.b2[k];
      const row = k * HIDDEN_DIM;
      for (let j = 0; j < HIDDEN_DIM; j++) {
        const hj = hiddenH[hOff + j];
        if (hj !== 0) s += hj * head.W2[row + j];
      }
      logits[k] = s;
      if (s > maxL) maxL = s;
    }

    let sumExp = 0;
    let pred = 0;
    let bestL = -Infinity;
    for (let k = 0; k < NUM_CLASSES; k++) {
      sumExp += Math.exp(logits[k] - maxL);
      if (logits[k] > bestL) {
        bestL = logits[k];
        pred = k;
      }
    }
    const logZ = maxL + Math.log(sumExp);
    totalLoss += logZ - logits[label];
    const conf = Math.exp(bestL - logZ);

    const ok = pred === label ? 1 : 0;
    if (ok) correct++;
    else {
      errorConfSum += conf;
      errorCount++;
    }
    if (mask) mask[idx] = ok;
    if (baselineMask) {
      if (baselineMask[idx] === 0 && ok === 1) fixed++;
      else if (baselineMask[idx] === 1 && ok === 0) broken++;
    }
  }

  const out: EvalReport = {
    n,
    correct,
    accuracy: correct / n,
    wilson95: wilsonCI(correct, n),
    loss: totalLoss / n,
    errorMeanConfidence: errorCount > 0 ? errorConfSum / errorCount : 0,
  };
  if (keepMask && mask) out.correctMask = mask;
  if (baselineMask) {
    out.flipsFixed = fixed;
    out.flipsBroken = broken;
    out.mcnemarP = mcnemarExactP(fixed, broken);
  }
  return out;
}

function computeHiddenFeatures(
  w: { W1: Float32Array; b1: Float32Array },
  x: Float32Array,
  count: number
): Float32Array {
  const feats = new Float32Array(count * HIDDEN_DIM);
  for (let idx = 0; idx < count; idx++) {
    const xOff = idx * INPUT_DIM;
    const hOff = idx * HIDDEN_DIM;
    for (let j = 0; j < HIDDEN_DIM; j++) {
      let s = w.b1[j];
      const row = j * INPUT_DIM;
      for (let i = 0; i < INPUT_DIM; i++) {
        const xi = x[xOff + i];
        if (xi !== 0) s += xi * w.W1[row + i];
      }
      feats[hOff + j] = s > 0 ? s : 0;
    }
  }
  return feats;
}

function trainW2Head(
  baseW: DecodedWeights,
  trainH: Float32Array,
  trainY: Uint8Array,
  sampleWeights: Float32Array,
  lr: number,
  epochs: number,
  seed: number,
  weightDecay = 1e-4
): { W2: Float32Array; b2: Float32Array } {
  const W2 = new Float32Array(baseW.W2);
  const b2 = new Float32Array(baseW.b2);
  const mW2 = new Float32Array(W2.length);
  const vW2 = new Float32Array(W2.length);
  const mb2 = new Float32Array(b2.length);
  const vb2 = new Float32Array(b2.length);
  const gW2 = new Float32Array(W2.length);
  const gb2 = new Float32Array(b2.length);

  const n = trainY.length;
  const order = new Int32Array(n);
  for (let i = 0; i < n; i++) order[i] = i;
  const rng = mulberry32(seed);
  const batchSize = Math.min(64, n);
  const logits = new Float64Array(NUM_CLASSES);
  const probs = new Float64Array(NUM_CLASSES);
  let step = 0;

  for (let ep = 0; ep < epochs; ep++) {
    for (let i = n - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = order[i];
      order[i] = order[j];
      order[j] = tmp;
    }

    for (let bStart = 0; bStart < n; bStart += batchSize) {
      const bEnd = Math.min(bStart + batchSize, n);
      gW2.fill(0);
      gb2.fill(0);
      let weightSum = 0;

      for (let b = bStart; b < bEnd; b++) {
        const idx = order[b];
        const hOff = idx * HIDDEN_DIM;
        const y = trainY[idx];
        const sw = sampleWeights[idx];
        weightSum += sw;

        let maxL = -Infinity;
        for (let k = 0; k < NUM_CLASSES; k++) {
          let s = b2[k];
          const row = k * HIDDEN_DIM;
          for (let j = 0; j < HIDDEN_DIM; j++) {
            const hj = trainH[hOff + j];
            if (hj !== 0) s += hj * W2[row + j];
          }
          logits[k] = s;
          if (s > maxL) maxL = s;
        }
        let sumExp = 0;
        for (let k = 0; k < NUM_CLASSES; k++) {
          const e = Math.exp(logits[k] - maxL);
          probs[k] = e;
          sumExp += e;
        }
        for (let k = 0; k < NUM_CLASSES; k++) {
          const dl = sw * (probs[k] / sumExp - (k === y ? 1 : 0));
          gb2[k] += dl;
          const row = k * HIDDEN_DIM;
          for (let j = 0; j < HIDDEN_DIM; j++) {
            const hj = trainH[hOff + j];
            if (hj !== 0) gW2[row + j] += dl * hj;
          }
        }
      }

      const invW = weightSum > 0 ? 1.0 / weightSum : 1.0;
      step++;
      const stepSize = (lr * Math.sqrt(1 - Math.pow(0.999, step))) / (1 - Math.pow(0.9, step));
      for (let i = 0; i < W2.length; i++) {
        const g = gW2[i] * invW + weightDecay * (W2[i] - baseW.W2[i]);
        mW2[i] = 0.9 * mW2[i] + 0.1 * g;
        vW2[i] = 0.999 * vW2[i] + 0.001 * g * g;
        W2[i] -= (stepSize * mW2[i]) / (Math.sqrt(vW2[i]) + 1e-8);
      }
      for (let i = 0; i < b2.length; i++) {
        const g = gb2[i] * invW;
        mb2[i] = 0.9 * mb2[i] + 0.1 * g;
        vb2[i] = 0.999 * vb2[i] + 0.001 * g * g;
        b2[i] -= (stepSize * mb2[i]) / (Math.sqrt(vb2[i]) + 1e-8);
      }
    }
  }
  return { W2, b2 };
}

function trainAllWeights(
  baseW: { W1: Float32Array; b1: Float32Array; W2: Float32Array; b2: Float32Array },
  sparseX: SparseImage[],
  trainY: Uint8Array,
  sampleWeights: Float32Array,
  lr: number,
  epochs: number,
  seed: number,
  weightDecay = 1e-4,
  anchorToBase = true,
  batchSizeOverride?: number
): { W1: Float32Array; b1: Float32Array; W2: Float32Array; b2: Float32Array } {
  // Transpose W1 [64, 784] -> W1T [784, 64] for contiguous inner loop
  const W1T = new Float32Array(INPUT_DIM * HIDDEN_DIM);
  const baseW1T = new Float32Array(INPUT_DIM * HIDDEN_DIM);
  for (let j = 0; j < HIDDEN_DIM; j++) {
    for (let i = 0; i < INPUT_DIM; i++) {
      const val = baseW.W1[j * INPUT_DIM + i];
      W1T[i * HIDDEN_DIM + j] = val;
      baseW1T[i * HIDDEN_DIM + j] = val;
    }
  }
  const b1 = new Float32Array(baseW.b1);
  const W2 = new Float32Array(baseW.W2);
  const b2 = new Float32Array(baseW.b2);

  const mW1T = new Float32Array(W1T.length);
  const vW1T = new Float32Array(W1T.length);
  const mb1 = new Float32Array(b1.length);
  const vb1 = new Float32Array(b1.length);
  const mW2 = new Float32Array(W2.length);
  const vW2 = new Float32Array(W2.length);
  const mb2 = new Float32Array(b2.length);
  const vb2 = new Float32Array(b2.length);

  const gW1T = new Float32Array(W1T.length);
  const gb1 = new Float32Array(b1.length);
  const gW2 = new Float32Array(W2.length);
  const gb2 = new Float32Array(b2.length);

  const n = trainY.length;
  const order = new Int32Array(n);
  for (let i = 0; i < n; i++) order[i] = i;
  const rng = mulberry32(seed);
  const batchSize = Math.min(batchSizeOverride ?? 128, n);
  const h = new Float32Array(HIDDEN_DIM);
  const dh = new Float32Array(HIDDEN_DIM);
  const logits = new Float64Array(NUM_CLASSES);
  const probs = new Float64Array(NUM_CLASSES);
  const dLogits = new Float32Array(NUM_CLASSES);
  let step = 0;

  for (let ep = 0; ep < epochs; ep++) {
    for (let i = n - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = order[i];
      order[i] = order[j];
      order[j] = tmp;
    }

    for (let bStart = 0; bStart < n; bStart += batchSize) {
      const bEnd = Math.min(bStart + batchSize, n);
      gW1T.fill(0);
      gb1.fill(0);
      gW2.fill(0);
      gb2.fill(0);
      let weightSum = 0;

      for (let b = bStart; b < bEnd; b++) {
        const idx = order[b];
        const sp = sparseX[idx];
        const y = trainY[idx];
        const sw = sampleWeights[idx];
        weightSum += sw;

        h.set(b1);
        const nnz = sp.idx.length;
        for (let p = 0; p < nnz; p++) {
          const xi = sp.val[p];
          const base = sp.idx[p] * HIDDEN_DIM;
          for (let j = 0; j < HIDDEN_DIM; j++) {
            h[j] += xi * W1T[base + j];
          }
        }
        for (let j = 0; j < HIDDEN_DIM; j++) {
          if (h[j] < 0) h[j] = 0;
        }

        let maxL = -Infinity;
        for (let k = 0; k < NUM_CLASSES; k++) {
          let s = b2[k];
          const row = k * HIDDEN_DIM;
          for (let j = 0; j < HIDDEN_DIM; j++) {
            const hj = h[j];
            if (hj !== 0) s += hj * W2[row + j];
          }
          logits[k] = s;
          if (s > maxL) maxL = s;
        }
        let sumExp = 0;
        for (let k = 0; k < NUM_CLASSES; k++) {
          const e = Math.exp(logits[k] - maxL);
          probs[k] = e;
          sumExp += e;
        }
        for (let k = 0; k < NUM_CLASSES; k++) {
          dLogits[k] = sw * (probs[k] / sumExp - (k === y ? 1 : 0));
        }

        dh.fill(0);
        for (let k = 0; k < NUM_CLASSES; k++) {
          const dl = dLogits[k];
          gb2[k] += dl;
          const row = k * HIDDEN_DIM;
          for (let j = 0; j < HIDDEN_DIM; j++) {
            const hj = h[j];
            if (hj !== 0) gW2[row + j] += dl * hj;
            dh[j] += dl * W2[row + j];
          }
        }
        for (let j = 0; j < HIDDEN_DIM; j++) {
          if (h[j] <= 0) dh[j] = 0;
          else gb1[j] += dh[j];
        }
        for (let p = 0; p < nnz; p++) {
          const xi = sp.val[p];
          const base = sp.idx[p] * HIDDEN_DIM;
          for (let j = 0; j < HIDDEN_DIM; j++) {
            const dj = dh[j];
            if (dj !== 0) gW1T[base + j] += xi * dj;
          }
        }
      }

      const invW = weightSum > 0 ? 1.0 / weightSum : 1.0;
      step++;
      const stepSize = (lr * Math.sqrt(1 - Math.pow(0.999, step))) / (1 - Math.pow(0.9, step));

      for (let i = 0; i < W1T.length; i++) {
        const ref = anchorToBase ? baseW1T[i] : 0;
        const g = gW1T[i] * invW + weightDecay * (W1T[i] - ref);
        mW1T[i] = 0.9 * mW1T[i] + 0.1 * g;
        vW1T[i] = 0.999 * vW1T[i] + 0.001 * g * g;
        W1T[i] -= (stepSize * mW1T[i]) / (Math.sqrt(vW1T[i]) + 1e-8);
      }
      for (let i = 0; i < b1.length; i++) {
        const g = gb1[i] * invW;
        mb1[i] = 0.9 * mb1[i] + 0.1 * g;
        vb1[i] = 0.999 * vb1[i] + 0.001 * g * g;
        b1[i] -= (stepSize * mb1[i]) / (Math.sqrt(vb1[i]) + 1e-8);
      }
      for (let i = 0; i < W2.length; i++) {
        const ref = anchorToBase ? baseW.W2[i] : 0;
        const g = gW2[i] * invW + weightDecay * (W2[i] - ref);
        mW2[i] = 0.9 * mW2[i] + 0.1 * g;
        vW2[i] = 0.999 * vW2[i] + 0.001 * g * g;
        W2[i] -= (stepSize * mW2[i]) / (Math.sqrt(vW2[i]) + 1e-8);
      }
      for (let i = 0; i < b2.length; i++) {
        const g = gb2[i] * invW;
        mb2[i] = 0.9 * mb2[i] + 0.1 * g;
        vb2[i] = 0.999 * vb2[i] + 0.001 * g * g;
        b2[i] -= (stepSize * mb2[i]) / (Math.sqrt(vb2[i]) + 1e-8);
      }
    }
  }

  const W1 = new Float32Array(HIDDEN_DIM * INPUT_DIM);
  for (let j = 0; j < HIDDEN_DIM; j++) {
    for (let i = 0; i < INPUT_DIM; i++) {
      W1[j * INPUT_DIM + i] = W1T[i * HIDDEN_DIM + j];
    }
  }
  return { W1, b1, W2, b2 };
}

function l2Diff(a: Float32Array, b: Float32Array): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    s += d * d;
  }
  return Math.sqrt(s);
}

function countChangedWeights(
  a: { W1: Float32Array; b1: Float32Array; W2: Float32Array; b2: Float32Array },
  b: { W1: Float32Array; b1: Float32Array; W2: Float32Array; b2: Float32Array },
  eps = 1e-7
): number {
  let c = 0;
  for (let i = 0; i < a.W1.length; i++) if (Math.abs(a.W1[i] - b.W1[i]) > eps) c++;
  for (let i = 0; i < a.b1.length; i++) if (Math.abs(a.b1[i] - b.b1[i]) > eps) c++;
  for (let i = 0; i < a.W2.length; i++) if (Math.abs(a.W2[i] - b.W2[i]) > eps) c++;
  for (let i = 0; i < a.b2.length; i++) if (Math.abs(a.b2[i] - b.b2[i]) > eps) c++;
  return c;
}

function aurocFromScores(posScores: number[], negScores: number[]): number {
  const combined: Array<{ s: number; pos: boolean }> = [];
  for (const s of posScores) combined.push({ s, pos: true });
  for (const s of negScores) combined.push({ s, pos: false });
  combined.sort((a, b) => b.s - a.s);
  const P = posScores.length;
  const N = negScores.length;
  let tp = 0;
  let fp = 0;
  let prevTp = 0;
  let prevFp = 0;
  let area = 0;
  for (let i = 0; i < combined.length; i++) {
    if (combined[i].pos) tp++;
    else fp++;
    if (i === combined.length - 1 || combined[i + 1].s !== combined[i].s) {
      area += ((fp - prevFp) * (tp + prevTp)) / 2;
      prevTp = tp;
      prevFp = fp;
    }
  }
  return area / (P * N);
}

function exportStateWeightsFile(
  root: string,
  stateId: string,
  filename: string,
  baseW: DecodedWeights,
  newW: { W1: Float32Array; b1: Float32Array; W2: Float32Array; b2: Float32Array }
) {
  const changedSynapsesW2: Array<{
    classIdx: number;
    neuronIdx: number;
    w0: number;
    wNew: number;
    dW: number;
  }> = [];

  for (let k = 0; k < NUM_CLASSES; k++) {
    for (let j = 0; j < HIDDEN_DIM; j++) {
      const idx = k * HIDDEN_DIM + j;
      const dW = newW.W2[idx] - baseW.W2[idx];
      if (Math.abs(dW) > 1e-6) {
        changedSynapsesW2.push({
          classIdx: k,
          neuronIdx: j,
          w0: Number(baseW.W2[idx].toFixed(6)),
          wNew: Number(newW.W2[idx].toFixed(6)),
          dW: Number(dW.toFixed(6)),
        });
      }
    }
  }

  const payload = {
    format: 'float32-base64-v1',
    stateId,
    architecture: {
      type: 'MLP',
      layers: [INPUT_DIM, HIDDEN_DIM, NUM_CLASSES],
      hiddenActivation: 'ReLU',
      outputActivation: 'Softmax',
      parameterCount: 50890,
      outputSynapses: 640,
    },
    layers: {
      W1: {
        name: 'W1',
        shape: [HIDDEN_DIM, INPUT_DIM],
        dtype: 'float32',
        data_b64: Buffer.from(newW.W1.buffer).toString('base64'),
      },
      b1: {
        name: 'b1',
        shape: [HIDDEN_DIM],
        dtype: 'float32',
        data_b64: Buffer.from(newW.b1.buffer).toString('base64'),
      },
      W2: {
        name: 'W2',
        shape: [NUM_CLASSES, HIDDEN_DIM],
        dtype: 'float32',
        data_b64: Buffer.from(newW.W2.buffer).toString('base64'),
      },
      b2: {
        name: 'b2',
        shape: [NUM_CLASSES],
        dtype: 'float32',
        data_b64: Buffer.from(newW.b2.buffer).toString('base64'),
      },
    },
  };

  const outBytes = Buffer.from(JSON.stringify(payload), 'utf-8');
  const outPath = path.join(root, 'public', 'weights', filename);
  fs.writeFileSync(outPath, outBytes);
  const sha256 = crypto.createHash('sha256').update(outBytes).digest('hex');

  return {
    weightsFile: `/weights/${filename}`,
    weightsSizeBytes: outBytes.length,
    weightsSha256: sha256,
    changedWeightsCount: countChangedWeights(baseW, newW, 1e-6),
    changedSynapsesW2,
  };
}

function main() {
  const globalStart = performance.now();
  const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
  const rawDir = path.join(root, 'data', 'raw');

  console.log('1. Loading patient weights and MNIST + Fashion-MNIST data...');
  const basePayload: WeightsPayload = JSON.parse(
    fs.readFileSync(path.join(root, 'public', 'weights', 'baseline_mlp.json'), 'utf-8')
  );
  const patient = decodeWeightsPayload(basePayload);

  const trainAllX = readIdxImages(path.join(rawDir, 'train-images-idx3-ubyte.gz')).data;
  const trainAllY = readIdxLabels(path.join(rawDir, 'train-labels-idx1-ubyte.gz'));
  const testCleanX = readIdxImages(path.join(rawDir, 't10k-images-idx3-ubyte.gz')).data;
  const testCleanY = readIdxLabels(path.join(rawDir, 't10k-labels-idx1-ubyte.gz'));
  const fashionAllX = readIdxImages(path.join(rawDir, 'fashion-t10k-images-idx3-ubyte.gz')).data;

  // Deterministic 55k / 5k split matching train_reference.ts (seed = 42)
  const rngSplit = mulberry32(SEED);
  const perm = new Int32Array(60000);
  for (let i = 0; i < 60000; i++) perm[i] = i;
  for (let i = 59999; i > 0; i--) {
    const j = Math.floor(rngSplit() * (i + 1));
    const tmp = perm[i];
    perm[i] = perm[j];
    perm[j] = tmp;
  }
  const train55kIndices = perm.slice(0, TRAIN_COUNT);
  const valIndices = perm.slice(TRAIN_COUNT, TRAIN_COUNT + VAL_COUNT);

  // Build val_clean (5,000) and replay (1,000 from train-55k with seed 0)
  const valCleanX = new Float32Array(VAL_COUNT * INPUT_DIM);
  const valCleanY = new Uint8Array(VAL_COUNT);
  for (let i = 0; i < VAL_COUNT; i++) {
    const src = train55kIndices[i];
    valCleanX.set(trainAllX.subarray(src * INPUT_DIM, (src + 1) * INPUT_DIM), i * INPUT_DIM);
    valCleanY[i] = trainAllY[src];
  }

  const rngReplay = mulberry32(0);
  const replayPerm = new Int32Array(TRAIN_COUNT);
  for (let i = 0; i < TRAIN_COUNT; i++) replayPerm[i] = i;
  for (let i = TRAIN_COUNT - 1; i > 0; i--) {
    const j = Math.floor(rngReplay() * (i + 1));
    const tmp = replayPerm[i];
    replayPerm[i] = replayPerm[j];
    replayPerm[j] = tmp;
  }
  const replaySetIndices = new Int32Array(1000);
  const replayUsed = new Set<number>();
  for (let i = 0; i < 1000; i++) {
    const trainIdx = train55kIndices[replayPerm[i]];
    replaySetIndices[i] = trainIdx;
    replayUsed.add(trainIdx);
  }
  const replayX = new Float32Array(1000 * INPUT_DIM);
  const replayY = new Uint8Array(1000);
  const replaySparse: SparseImage[] = [];
  for (let i = 0; i < 1000; i++) {
    const src = replaySetIndices[i];
    replayX.set(trainAllX.subarray(src * INPUT_DIM, (src + 1) * INPUT_DIM), i * INPUT_DIM);
    replayY[i] = trainAllY[src];
    replaySparse.push(toSparse(replayX, i * INPUT_DIM));
  }
  const replayH = computeHiddenFeatures(patient, replayX, 1000);

  // Build distorted val & test sets + sparse representations + frozen patient hidden features
  const buildSparseArray = (x: Float32Array, count: number): SparseImage[] => {
    const out: SparseImage[] = new Array(count);
    for (let i = 0; i < count; i++) out[i] = toSparse(x, i * INPUT_DIM);
    return out;
  };
  const valCleanSparse = buildSparseArray(valCleanX, VAL_COUNT);
  const testCleanSparse = buildSparseArray(testCleanX, 10000);
  const testCleanH = computeHiddenFeatures(patient, testCleanX, 10000);

  const valDistortedX: Record<DistortionFamily, Float32Array> = {} as any;
  const valDistortedSparse: Record<DistortionFamily, SparseImage[]> = {} as any;
  const testDistortedX: Record<DistortionFamily, Float32Array> = {} as any;
  const testDistortedSparse: Record<DistortionFamily, SparseImage[]> = {} as any;
  const testDistortedH: Record<DistortionFamily, Float32Array> = {} as any;
  for (const fam of DISTORTION_FAMILIES) {
    const vx = new Float32Array(VAL_COUNT * INPUT_DIM);
    for (let i = 0; i < VAL_COUNT; i++) {
      applyDistortion28x28(valCleanX, i * INPUT_DIM, fam, vx, i * INPUT_DIM);
    }
    valDistortedX[fam] = vx;
    valDistortedSparse[fam] = buildSparseArray(vx, VAL_COUNT);

    const tx = new Float32Array(10000 * INPUT_DIM);
    for (let i = 0; i < 10000; i++) {
      applyDistortion28x28(testCleanX, i * INPUT_DIM, fam, tx, i * INPUT_DIM);
    }
    testDistortedX[fam] = tx;
    testDistortedSparse[fam] = buildSparseArray(tx, 10000);
    testDistortedH[fam] = computeHiddenFeatures(patient, tx, 10000);
  }

  // Helper to build repair set R_<family>_s<seed> of size 1000 from non-replay train-55k
  const nonReplayTrain = Array.from(train55kIndices).filter((idx) => !replayUsed.has(idx));
  const getRepairSet = (fam: DistortionFamily, seedIdx: number) => {
    const famIdx = DISTORTION_FAMILIES.indexOf(fam);
    const rng = mulberry32(1000 + seedIdx * 100 + famIdx);
    const x = new Float32Array(1000 * INPUT_DIM);
    const y = new Uint8Array(1000);
    const sparse: SparseImage[] = [];
    const chosen = new Set<number>();
    let filled = 0;
    while (filled < 1000) {
      const pick = nonReplayTrain[Math.floor(rng() * nonReplayTrain.length)];
      if (chosen.has(pick)) continue;
      chosen.add(pick);
      applyDistortion28x28(trainAllX, pick * INPUT_DIM, fam, x, filled * INPUT_DIM);
      y[filled] = trainAllY[pick];
      sparse.push(toSparse(x, filled * INPUT_DIM));
      filled++;
    }
    const h = computeHiddenFeatures(patient, x, 1000);
    return { x, y, sparse, h };
  };

  // --- STEP 1: Breakage Curves (Patient A0) ---
  console.log('2. Evaluating unmodified patient A0 (breakage curves)...');
  const a0Clean = evaluateHeadFromHidden(patient, testCleanH, testCleanY, undefined, true);
  const a0CleanVal = evaluateSparseModel(patient, valCleanSparse, valCleanY, undefined, true);
  const breakage: Record<string, EvalReport> = {
    clean: { ...a0Clean, correctMask: undefined },
  };
  const a0TestMasks: Record<string, Uint8Array> = {
    clean: a0Clean.correctMask!,
  };
  const a0ValMasks: Record<string, Uint8Array> = {
    clean: a0CleanVal.correctMask!,
  };

  for (const fam of DISTORTION_FAMILIES) {
    const res = evaluateHeadFromHidden(patient, testDistortedH[fam], testCleanY, undefined, true);
    a0TestMasks[fam] = res.correctMask!;
    breakage[fam] = { ...res, correctMask: undefined };

    const vRes = evaluateSparseModel(patient, valDistortedSparse[fam], valCleanY, undefined, true);
    a0ValMasks[fam] = vRes.correctMask!;
    console.log(
      `  A0 ${fam.padEnd(7)}: ${(res.accuracy * 100).toFixed(2)}% [${(res.wilson95[0] * 100).toFixed(2)}%, ${(res.wilson95[1] * 100).toFixed(2)}%] (err conf ${(res.errorMeanConfidence * 100).toFixed(1)}%)`
    );
  }

  // --- Hyperparameter Tuning strictly on VAL ---
  console.log('3. Tuning A1 / A2 hyperparameters strictly on validation (narrow, n=100)...');
  const tuneR = getRepairSet('narrow', 0);
  const buildCombinedH = (rH: Float32Array, rY: Uint8Array, n: number, replayWeight: number) => {
    const total = n + 1000;
    const h = new Float32Array(total * HIDDEN_DIM);
    h.set(rH.subarray(0, n * HIDDEN_DIM), 0);
    h.set(replayH, n * HIDDEN_DIM);
    const y = new Uint8Array(total);
    y.set(rY.subarray(0, n), 0);
    y.set(replayY, n);
    const sw = new Float32Array(total);
    for (let i = 0; i < n; i++) sw[i] = 1.0;
    for (let i = 0; i < 1000; i++) sw[n + i] = (n / 1000) * replayWeight;
    return { h, y, sw };
  };

  const buildCombinedSparse = (
    rSp: SparseImage[],
    rY: Uint8Array,
    n: number,
    replayWeight: number
  ) => {
    const total = n + 1000;
    const sp = rSp.slice(0, n).concat(replaySparse);
    const y = new Uint8Array(total);
    y.set(rY.subarray(0, n), 0);
    y.set(replayY, n);
    const sw = new Float32Array(total);
    for (let i = 0; i < n; i++) sw[i] = 1.0;
    for (let i = 0; i < 1000; i++) sw[n + i] = (n / 1000) * replayWeight;
    return { sp, y, sw };
  };

  const valSweepA1: Array<{ lr: number; valFamAcc: number; valCleanAcc: number; score: number }> = [];
  let bestA1Lr = 0.01;
  let bestA1Score = -1;
  for (const lr of [0.005, 0.01, 0.02]) {
    const { h, y, sw } = buildCombinedH(tuneR.h, tuneR.y, 100, 1.0);
    const head = trainW2Head(patient, h, y, sw, lr, 30, 100);
    const cand = { W1: patient.W1, b1: patient.b1, W2: head.W2, b2: head.b2 };
    const vf = evaluateSparseModel(cand, valDistortedSparse.narrow, valCleanY);
    const vc = evaluateSparseModel(cand, valCleanSparse, valCleanY);
    const score = 0.5 * vf.accuracy + 0.5 * vc.accuracy;
    valSweepA1.push({ lr, valFamAcc: vf.accuracy, valCleanAcc: vc.accuracy, score });
    if (score > bestA1Score) {
      bestA1Score = score;
      bestA1Lr = lr;
    }
  }

  const valSweepA2: Array<{ lr: number; valFamAcc: number; valCleanAcc: number; score: number }> = [];
  let bestA2Lr = 0.001;
  let bestA2Score = -1;
  for (const lr of [0.0005, 0.001, 0.002]) {
    const { sp, y, sw } = buildCombinedSparse(tuneR.sparse, tuneR.y, 100, 1.0);
    const full = trainAllWeights(patient, sp, y, sw, lr, 18, 100);
    const vf = evaluateSparseModel(full, valDistortedSparse.narrow, valCleanY);
    const vc = evaluateSparseModel(full, valCleanSparse, valCleanY);
    const score = 0.5 * vf.accuracy + 0.5 * vc.accuracy;
    valSweepA2.push({ lr, valFamAcc: vf.accuracy, valCleanAcc: vc.accuracy, score });
    if (score > bestA2Score) {
      bestA2Score = score;
      bestA2Lr = lr;
    }
  }
  console.log(`  Selected A1 lr=${bestA1Lr}, A2 lr=${bestA2Lr} (strictly from val).`);

  // --- STEP 2: Repair A1, A2, A3 across 6 families x 4 n-sizes x 5 seeds ---
  console.log('4. Running A1 (W2,b2), A2 (All), A3 (Random Control) across 6 families x 4 n x 5 seeds...');
  const N_SIZES = [10, 30, 100, 1000] as const;
  const NUM_SEEDS = 5;

  const repairGrid: Record<string, any> = {};
  let showcaseA1Narrow: { W1: Float32Array; b1: Float32Array; W2: Float32Array; b2: Float32Array } | null = null;
  let showcaseA2Narrow: { W1: Float32Array; b1: Float32Array; W2: Float32Array; b2: Float32Array } | null = null;
  let showcaseA1Thick: { W1: Float32Array; b1: Float32Array; W2: Float32Array; b2: Float32Array } | null = null;

  for (const fam of DISTORTION_FAMILIES) {
    repairGrid[fam] = {};
    const rSeeds = Array.from({ length: NUM_SEEDS }, (_, s) => getRepairSet(fam, s));

    for (const n of N_SIZES) {
      const a1Runs: any[] = [];
      const a2Runs: any[] = [];
      const a3Runs: any[] = [];

      for (let s = 0; s < NUM_SEEDS; s++) {
        const rSet = rSeeds[s];

        // A1: W2, b2 only (W1,b1 frozen -> evaluateHeadFromHidden)
        const tA1 = performance.now();
        const combH = buildCombinedH(rSet.h, rSet.y, n, 1.0);
        const head = trainW2Head(patient, combH.h, combH.y, combH.sw, bestA1Lr, 30, 500 + s);
        const a1W = { W1: patient.W1, b1: patient.b1, W2: head.W2, b2: head.b2 };
        const a1Time = (performance.now() - tA1) / 1000;
        const a1Fam = evaluateHeadFromHidden(head, testDistortedH[fam], testCleanY, a0TestMasks[fam]);
        const a1Clean = evaluateHeadFromHidden(head, testCleanH, testCleanY, a0TestMasks.clean);
        a1Runs.push({
          seed: s,
          timeSec: a1Time,
          changedWeights: countChangedWeights(patient, a1W),
          family: a1Fam,
          clean: a1Clean,
        });

        // A2: All weights
        const tA2 = performance.now();
        const combSp = buildCombinedSparse(rSet.sparse, rSet.y, n, 1.0);
        const a2W = trainAllWeights(patient, combSp.sp, combSp.y, combSp.sw, bestA2Lr, 18, 700 + s);
        const a2Time = (performance.now() - tA2) / 1000;
        const a2Fam = evaluateSparseModel(a2W, testDistortedSparse[fam], testCleanY, a0TestMasks[fam]);
        const a2Clean = evaluateSparseModel(a2W, testCleanSparse, testCleanY, a0TestMasks.clean);
        a2Runs.push({
          seed: s,
          timeSec: a2Time,
          changedWeights: countChangedWeights(patient, a2W),
          family: a2Fam,
          clean: a2Clean,
        });

        // A3: Random perturbation control with matched L2 delta norm on W2, b2
        const targetNormW2 = l2Diff(a1W.W2, patient.W2);
        const targetNormB2 = l2Diff(a1W.b2, patient.b2);
        const rngA3 = mulberry32(9000 + s * 17);
        const randW2 = new Float32Array(patient.W2.length);
        const randB2 = new Float32Array(patient.b2.length);
        let sqW = 0;
        for (let i = 0; i < randW2.length; i++) {
          const g = rngA3() * 2 - 1;
          randW2[i] = g;
          sqW += g * g;
        }
        const scaleW = sqW > 0 ? targetNormW2 / Math.sqrt(sqW) : 0;
        for (let i = 0; i < randW2.length; i++) randW2[i] = patient.W2[i] + randW2[i] * scaleW;
        let sqB = 0;
        for (let i = 0; i < randB2.length; i++) {
          const g = rngA3() * 2 - 1;
          randB2[i] = g;
          sqB += g * g;
        }
        const scaleB = sqB > 0 ? targetNormB2 / Math.sqrt(sqB) : 0;
        for (let i = 0; i < randB2.length; i++) randB2[i] = patient.b2[i] + randB2[i] * scaleB;
        const a3W = { W1: patient.W1, b1: patient.b1, W2: randW2, b2: randB2 };
        const a3Fam = evaluateHeadFromHidden(a3W, testDistortedH[fam], testCleanY, a0TestMasks[fam]);
        const a3Clean = evaluateHeadFromHidden(a3W, testCleanH, testCleanY, a0TestMasks.clean);
        a3Runs.push({
          seed: s,
          timeSec: 0.001,
          changedWeights: countChangedWeights(patient, a3W),
          family: a3Fam,
          clean: a3Clean,
        });

        if (n === 1000 && s === 0) {
          if (fam === 'narrow') {
            showcaseA1Narrow = a1W;
            showcaseA2Narrow = a2W;
          } else if (fam === 'thick') {
            showcaseA1Thick = a1W;
          }
        }
      }

      const summarize = (runs: any[]) => {
        const famAccs = runs.map((r) => r.family.accuracy);
        const cleanAccs = runs.map((r) => r.clean.accuracy);
        const mean = (arr: number[]) => arr.reduce((a, b) => a + b, 0) / arr.length;
        const std = (arr: number[]) => {
          const m = mean(arr);
          return Math.sqrt(arr.reduce((a, b) => a + (b - m) ** 2, 0) / arr.length);
        };
        return {
          meanFamilyAcc: mean(famAccs),
          stdFamilyAcc: std(famAccs),
          meanCleanAcc: mean(cleanAccs),
          stdCleanAcc: std(cleanAccs),
          meanTimeSec: mean(runs.map((r) => r.timeSec)),
          meanChangedWeights: mean(runs.map((r) => r.changedWeights)),
          seed0: runs[0],
        };
      };

      repairGrid[fam][String(n)] = {
        A1: summarize(a1Runs),
        A2: summarize(a2Runs),
        A3: summarize(a3Runs),
      };
    }
    console.log(
      `  ${fam.padEnd(7)} n=1000 | A1=${(repairGrid[fam]['1000'].A1.meanFamilyAcc * 100).toFixed(2)}% (clean ${(repairGrid[fam]['1000'].A1.meanCleanAcc * 100).toFixed(2)}%) | A2=${(repairGrid[fam]['1000'].A2.meanFamilyAcc * 100).toFixed(2)}% (clean ${(repairGrid[fam]['1000'].A2.meanCleanAcc * 100).toFixed(2)}%)`
    );
  }

  // --- STEP 2b: A7 From scratch with augmentation + leave-one-family-out ---
  console.log('5. Training A7 from scratch (all-family augmentation + 6 leave-one-family-out)...');
  const train55kCleanSparse: SparseImage[] = [];
  const train55kY = new Uint8Array(TRAIN_COUNT);
  for (let i = 0; i < TRAIN_COUNT; i++) {
    const src = train55kIndices[i];
    train55kY[i] = trainAllY[src];
  }

  const runA7Variant = (variantName: string, excludedFamily: DistortionFamily | null, seed: number) => {
    const t0 = performance.now();
    const rng = mulberry32(seed);
    const activeFamilies = excludedFamily
      ? DISTORTION_FAMILIES.filter((f) => f !== excludedFamily)
      : [...DISTORTION_FAMILIES];
    const tmpImg = new Float32Array(INPUT_DIM);
    const augSparse: SparseImage[] = new Array(TRAIN_COUNT);
    const sw = new Float32Array(TRAIN_COUNT).fill(1.0);

    for (let i = 0; i < TRAIN_COUNT; i++) {
      const src = train55kIndices[i];
      const choice = Math.floor(rng() * (activeFamilies.length + 1));
      if (choice === 0) {
        augSparse[i] = toSparse(trainAllX, src * INPUT_DIM);
      } else {
        applyDistortion28x28(trainAllX, src * INPUT_DIM, activeFamilies[choice - 1], tmpImg, 0);
        augSparse[i] = toSparse(tmpImg, 0);
      }
    }

    // Fresh Kaiming/Xavier init
    const gRng = mulberry32(seed + 11);
    const gauss = () => {
      let u = 0;
      let v = 0;
      while (u === 0) u = gRng();
      while (v === 0) v = gRng();
      return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
    };
    const initW = {
      W1: new Float32Array(HIDDEN_DIM * INPUT_DIM),
      b1: new Float32Array(HIDDEN_DIM),
      W2: new Float32Array(NUM_CLASSES * HIDDEN_DIM),
      b2: new Float32Array(NUM_CLASSES),
    };
    const s1 = Math.sqrt(2 / INPUT_DIM);
    const s2 = Math.sqrt(1 / HIDDEN_DIM);
    for (let i = 0; i < initW.W1.length; i++) initW.W1[i] = gauss() * s1;
    for (let i = 0; i < initW.W2.length; i++) initW.W2[i] = gauss() * s2;

    const trained = trainAllWeights(initW, augSparse, train55kY, sw, 1.5e-3, 12, seed, 1e-4, false, 256);
    const timeSec = (performance.now() - t0) / 1000;

    const scores: Record<string, EvalReport> = {
      clean: {
        ...evaluateSparseModel(trained, testCleanSparse, testCleanY, a0TestMasks.clean),
        correctMask: undefined,
      },
    };
    for (const fam of DISTORTION_FAMILIES) {
      scores[fam] = {
        ...evaluateSparseModel(trained, testDistortedSparse[fam], testCleanY, a0TestMasks[fam]),
        correctMask: undefined,
      };
    }
    console.log(
      `  A7 ${variantName.padEnd(14)}: clean=${(scores.clean.accuracy * 100).toFixed(2)}% | narrow=${(scores.narrow.accuracy * 100).toFixed(2)}% | rot90=${(scores.rot90.accuracy * 100).toFixed(2)}% (${timeSec.toFixed(1)}s)`
    );
    return { variantName, excludedFamily, timeSec, parameters: 50890, scores };
  };

  const a7Results: Record<string, any> = {
    all_families: runA7Variant('all_families', null, 3000),
  };
  for (let i = 0; i < DISTORTION_FAMILIES.length; i++) {
    const fam = DISTORTION_FAMILIES[i];
    a7Results[`without_${fam}`] = runA7Variant(`without_${fam}`, fam, 3100 + i);
  }

  // --- STEP 3: A5 Sparse Agent Repair (narrow & thick, budgets 10, 50, 200, 3 runs) ---
  console.log('6. Running A5a (analytic, no optimizer) & A5b (sparse gradient-guided) for narrow & thick...');
  const a5Budgets = [10, 50, 200] as const;
  const a5Families: DistortionFamily[] = ['narrow', 'thick'];
  const a5LogLines: string[] = [
    '# Журнал эксперимента A5 (ограниченный ремонт весов: narrow и thick)',
    '',
    'Видимые данные: только R (n=1000) и replay (1000 чистых примеров).',
    'Ветка A5a: без оптимизатора (аналитический контрастивный отбор и замкнутый шаг по скрытым активациям).',
    'Ветка A5b: градиентный отбор топ-k весов + оптимизация только выбранных k синапсов (остальные заморожены).',
    '',
  ];

  const a5Results: Record<string, any> = {};
  let showcaseA5bNarrow50: { W1: Float32Array; b1: Float32Array; W2: Float32Array; b2: Float32Array } | null = null;
  let showcaseA5bThick50: { W1: Float32Array; b1: Float32Array; W2: Float32Array; b2: Float32Array } | null = null;

  for (const fam of a5Families) {
    a5Results[fam] = {};
    for (const budget of a5Budgets) {
      const a5aRuns: any[] = [];
      const a5bRuns: any[] = [];

      for (let runIdx = 0; runIdx < 3; runIdx++) {
        const rSet = getRepairSet(fam, runIdx);
        const combH = buildCombinedH(rSet.h, rSet.y, 1000, 1.0);

        // --- A5a: Analytic / No optimizer ---
        const t5a = performance.now();
        // Compute analytic gradient of cross-entropy on R + replay with respect to W2 ONLY (closed-form single-step sensitivity)
        const gradW2 = new Float64Array(patient.W2.length);
        const logits = new Float64Array(NUM_CLASSES);
        const probs = new Float64Array(NUM_CLASSES);
        let totalW = 0;
        for (let idx = 0; idx < combH.y.length; idx++) {
          const hOff = idx * HIDDEN_DIM;
          const y = combH.y[idx];
          const sw = combH.sw[idx];
          totalW += sw;
          let maxL = -Infinity;
          for (let k = 0; k < NUM_CLASSES; k++) {
            let s = patient.b2[k];
            const row = k * HIDDEN_DIM;
            for (let j = 0; j < HIDDEN_DIM; j++) s += combH.h[hOff + j] * patient.W2[row + j];
            logits[k] = s;
            if (s > maxL) maxL = s;
          }
          let sumE = 0;
          for (let k = 0; k < NUM_CLASSES; k++) {
            const e = Math.exp(logits[k] - maxL);
            probs[k] = e;
            sumE += e;
          }
          for (let k = 0; k < NUM_CLASSES; k++) {
            const dl = sw * (probs[k] / sumE - (k === y ? 1 : 0));
            const row = k * HIDDEN_DIM;
            for (let j = 0; j < HIDDEN_DIM; j++) {
              gradW2[row + j] += dl * combH.h[hOff + j];
            }
          }
        }
        // Rank top-k synapses in W2 analytically by |gradW2|
        const rankedW2 = Array.from({ length: gradW2.length }, (_, i) => ({
          i,
          g: gradW2[i] / totalW,
          abs: Math.abs(gradW2[i]),
        })).sort((a, b) => b.abs - a.abs);

        // Calibrate scalar step alpha strictly on R + replay loss (line search over 6 analytic scales)
        let bestAlpha = 0.5;
        let bestLoss = Infinity;
        for (const alpha of [0.1, 0.25, 0.5, 1.0, 2.0, 4.0]) {
          const candW2 = new Float32Array(patient.W2);
          for (let m = 0; m < budget; m++) {
            const item = rankedW2[m];
            candW2[item.i] -= alpha * item.g;
          }
          // Evaluate loss on R + replay ONLY
          let lSum = 0;
          for (let idx = 0; idx < combH.y.length; idx++) {
            const hOff = idx * HIDDEN_DIM;
            let maxL = -Infinity;
            for (let k = 0; k < NUM_CLASSES; k++) {
              let s = patient.b2[k];
              const row = k * HIDDEN_DIM;
              for (let j = 0; j < HIDDEN_DIM; j++) s += combH.h[hOff + j] * candW2[row + j];
              logits[k] = s;
              if (s > maxL) maxL = s;
            }
            let sumE = 0;
            for (let k = 0; k < NUM_CLASSES; k++) sumE += Math.exp(logits[k] - maxL);
            lSum += combH.sw[idx] * (maxL + Math.log(sumE) - logits[combH.y[idx]]);
          }
          if (lSum < bestLoss) {
            bestLoss = lSum;
            bestAlpha = alpha;
          }
        }
        const a5aW2 = new Float32Array(patient.W2);
        for (let m = 0; m < budget; m++) {
          a5aW2[rankedW2[m].i] -= bestAlpha * rankedW2[m].g;
        }
        const a5aW = { W1: patient.W1, b1: patient.b1, W2: a5aW2, b2: patient.b2 };
        const a5aTime = (performance.now() - t5a) / 1000;
        const a5aFam = evaluateHeadFromHidden(a5aW, testDistortedH[fam], testCleanY, a0TestMasks[fam]);
        const a5aClean = evaluateHeadFromHidden(a5aW, testCleanH, testCleanY, a0TestMasks.clean);
        a5aRuns.push({
          run: runIdx,
          steps: 1,
          timeSec: a5aTime,
          changedWeights: countChangedWeights(patient, a5aW),
          family: a5aFam,
          clean: a5aClean,
        });

        // --- A5b: Gradient-guided sparse optimization over top-k W2 synapses ---
        const t5b = performance.now();
        const a5bW2 = new Float32Array(patient.W2);
        const maskIndices = rankedW2.slice(0, budget).map((r) => r.i);
        const mSub = new Float32Array(budget);
        const vSub = new Float32Array(budget);
        const gSub = new Float32Array(budget);
        const steps = 60;
        const lr5b = 0.03;
        for (let st = 1; st <= steps; st++) {
          gSub.fill(0);
          for (let idx = 0; idx < combH.y.length; idx++) {
            const hOff = idx * HIDDEN_DIM;
            const y = combH.y[idx];
            const sw = combH.sw[idx];
            let maxL = -Infinity;
            for (let k = 0; k < NUM_CLASSES; k++) {
              let s = patient.b2[k];
              const row = k * HIDDEN_DIM;
              for (let j = 0; j < HIDDEN_DIM; j++) s += combH.h[hOff + j] * a5bW2[row + j];
              logits[k] = s;
              if (s > maxL) maxL = s;
            }
            let sumE = 0;
            for (let k = 0; k < NUM_CLASSES; k++) {
              const e = Math.exp(logits[k] - maxL);
              probs[k] = e;
              sumE += e;
            }
            for (let m = 0; m < budget; m++) {
              const flatIdx = maskIndices[m];
              const k = Math.floor(flatIdx / HIDDEN_DIM);
              const j = flatIdx % HIDDEN_DIM;
              const dl = sw * (probs[k] / sumE - (k === y ? 1 : 0));
              gSub[m] += dl * combH.h[hOff + j];
            }
          }
          const stepSize = (lr5b * Math.sqrt(1 - Math.pow(0.999, st))) / (1 - Math.pow(0.9, st));
          for (let m = 0; m < budget; m++) {
            const flatIdx = maskIndices[m];
            const g = gSub[m] / totalW + 1e-4 * (a5bW2[flatIdx] - patient.W2[flatIdx]);
            mSub[m] = 0.9 * mSub[m] + 0.1 * g;
            vSub[m] = 0.999 * vSub[m] + 0.001 * g * g;
            a5bW2[flatIdx] -= (stepSize * mSub[m]) / (Math.sqrt(vSub[m]) + 1e-8);
          }
        }
        const a5bW = { W1: patient.W1, b1: patient.b1, W2: a5bW2, b2: patient.b2 };
        const a5bTime = (performance.now() - t5b) / 1000;
        const a5bFam = evaluateHeadFromHidden(a5bW, testDistortedH[fam], testCleanY, a0TestMasks[fam]);
        const a5bClean = evaluateHeadFromHidden(a5bW, testCleanH, testCleanY, a0TestMasks.clean);
        a5bRuns.push({
          run: runIdx,
          steps,
          timeSec: a5bTime,
          changedWeights: countChangedWeights(patient, a5bW),
          family: a5bFam,
          clean: a5bClean,
        });

        if (budget === 50 && runIdx === 0) {
          if (fam === 'narrow') showcaseA5bNarrow50 = a5bW;
          if (fam === 'thick') showcaseA5bThick50 = a5bW;
        }

        a5LogLines.push(
          `- [${fam} | k=${budget} | run=${runIdx}] A5a: fam=${(a5aFam.accuracy * 100).toFixed(2)}% clean=${(a5aClean.accuracy * 100).toFixed(2)}% (alpha=${bestAlpha}, 1 шаг, ${a5aTime.toFixed(3)}s) | A5b: fam=${(a5bFam.accuracy * 100).toFixed(2)}% clean=${(a5bClean.accuracy * 100).toFixed(2)}% (${steps} шагов, ${a5bTime.toFixed(3)}s)`
        );
      }

      const avg = (runs: any[]) => ({
        meanFamilyAcc: runs.reduce((a, b) => a + b.family.accuracy, 0) / runs.length,
        meanCleanAcc: runs.reduce((a, b) => a + b.clean.accuracy, 0) / runs.length,
        meanTimeSec: runs.reduce((a, b) => a + b.timeSec, 0) / runs.length,
        changedWeights: runs[0].changedWeights,
        run0: runs[0],
      });

      a5Results[fam][String(budget)] = {
        A5a: avg(a5aRuns),
        A5b: avg(a5bRuns),
      };
      console.log(
        `  A5 ${fam.padEnd(6)} k=${String(budget).padStart(3)} | A5a=${(a5Results[fam][String(budget)].A5a.meanFamilyAcc * 100).toFixed(2)}% (clean ${(a5Results[fam][String(budget)].A5a.meanCleanAcc * 100).toFixed(2)}%) | A5b=${(a5Results[fam][String(budget)].A5b.meanFamilyAcc * 100).toFixed(2)}% (clean ${(a5Results[fam][String(budget)].A5b.meanCleanAcc * 100).toFixed(2)}%)`
      );
    }
  }

  // --- STEP 4: A6 Add Neurons (k = 1, 2, 4, 8, 16), random vs prototype init ---
  console.log('7. Running A6 (Add Neurons k = 1, 2, 4, 8, 16; random vs prototype init)...');
  const a6Ks = [1, 2, 4, 8, 16] as const;
  const a6Families: DistortionFamily[] = ['rot90', 'wide', 'narrow', 'thick'];
  const a6Results: Record<string, any> = {};

  for (const fam of a6Families) {
    a6Results[fam] = {};
    const rSet = getRepairSet(fam, 0);
    // Identify misclassified vs correctly classified samples in R for prototype init
    const wrongMask = new Uint8Array(1000);
    const hTmp = new Float32Array(HIDDEN_DIM);
    const logitsTmp = new Float64Array(NUM_CLASSES);
    const meanWrong = new Float32Array(INPUT_DIM);
    const meanCorrect = new Float32Array(INPUT_DIM);
    let wrongN = 0;
    let corrN = 0;
    for (let idx = 0; idx < 1000; idx++) {
      const off = idx * INPUT_DIM;
      for (let j = 0; j < HIDDEN_DIM; j++) {
        let s = patient.b1[j];
        const row = j * INPUT_DIM;
        for (let i = 0; i < INPUT_DIM; i++) {
          const xi = rSet.x[off + i];
          if (xi !== 0) s += xi * patient.W1[row + i];
        }
        hTmp[j] = s > 0 ? s : 0;
      }
      let bestK = 0;
      let bestL = -Infinity;
      for (let k = 0; k < NUM_CLASSES; k++) {
        let s = patient.b2[k];
        const row = k * HIDDEN_DIM;
        for (let j = 0; j < HIDDEN_DIM; j++) s += hTmp[j] * patient.W2[row + j];
        logitsTmp[k] = s;
        if (s > bestL) {
          bestL = s;
          bestK = k;
        }
      }
      if (bestK === rSet.y[idx]) {
        corrN++;
        for (let i = 0; i < INPUT_DIM; i++) meanCorrect[i] += rSet.x[off + i];
      } else {
        wrongMask[idx] = 1;
        wrongN++;
        for (let i = 0; i < INPUT_DIM; i++) meanWrong[i] += rSet.x[off + i];
      }
    }
    const protoVec = new Float32Array(INPUT_DIM);
    let protoNorm = 0;
    for (let i = 0; i < INPUT_DIM; i++) {
      const dw = (wrongN > 0 ? meanWrong[i] / wrongN : 0) - (corrN > 0 ? meanCorrect[i] / corrN : 0);
      protoVec[i] = dw;
      protoNorm += dw * dw;
    }
    protoNorm = Math.sqrt(protoNorm) || 1;
    for (let i = 0; i < INPUT_DIM; i++) protoVec[i] /= protoNorm;

    // Precompute base logits (frozen part) for R + replay!
    const combTotal = 2000;
    const combX = new Float32Array(combTotal * INPUT_DIM);
    combX.set(rSet.x, 0);
    combX.set(replayX, 1000 * INPUT_DIM);
    const combY = new Uint8Array(combTotal);
    combY.set(rSet.y, 0);
    combY.set(replayY, 1000);
    const combSparse = rSet.sparse.concat(replaySparse);
    const baseLogits = new Float32Array(combTotal * NUM_CLASSES);
    const combBaseH = new Float32Array(combTotal * HIDDEN_DIM);
    combBaseH.set(rSet.h, 0);
    combBaseH.set(replayH, 1000 * HIDDEN_DIM);
    for (let idx = 0; idx < combTotal; idx++) {
      const hOff = idx * HIDDEN_DIM;
      const lOff = idx * NUM_CLASSES;
      for (let c = 0; c < NUM_CLASSES; c++) {
        let s = patient.b2[c];
        const row = c * HIDDEN_DIM;
        for (let j = 0; j < HIDDEN_DIM; j++) s += combBaseH[hOff + j] * patient.W2[row + j];
        baseLogits[lOff + c] = s;
      }
    }

    for (const kNew of a6Ks) {
      a6Results[fam][String(kNew)] = {};
      for (const initMode of ['random', 'prototype'] as const) {
        const t0 = performance.now();
        const rng = mulberry32(6000 + kNew * 13);
        const newW1 = new Float32Array(kNew * INPUT_DIM);
        const newB1 = new Float32Array(kNew);
        const newW2 = new Float32Array(NUM_CLASSES * kNew); // Strictly 0 at init!

        for (let j = 0; j < kNew; j++) {
          const row = j * INPUT_DIM;
          for (let i = 0; i < INPUT_DIM; i++) {
            const noise = (rng() * 2 - 1) * 0.05;
            newW1[row + i] = initMode === 'prototype' ? protoVec[i] * 0.5 + noise * 0.2 : noise;
          }
        }

        // Train ONLY newW1, newB1, newW2 on R + replay (2000 samples, 25 epochs)
        const mW1 = new Float32Array(newW1.length);
        const vW1 = new Float32Array(newW1.length);
        const mb1 = new Float32Array(newB1.length);
        const vb1 = new Float32Array(newB1.length);
        const mW2 = new Float32Array(newW2.length);
        const vW2 = new Float32Array(newW2.length);
        const gW1 = new Float32Array(newW1.length);
        const gb1 = new Float32Array(newB1.length);
        const gW2 = new Float32Array(newW2.length);

        const hNew = new Float32Array(kNew);
        const dhNew = new Float32Array(kNew);
        const logits = new Float64Array(NUM_CLASSES);
        const probs = new Float64Array(NUM_CLASSES);
        const order = new Int32Array(combTotal);
        for (let i = 0; i < combTotal; i++) order[i] = i;
        let step = 0;
        const batchSize = 64;
        const lr6 = 0.005;

        for (let ep = 0; ep < 25; ep++) {
          for (let i = combTotal - 1; i > 0; i--) {
            const j = Math.floor(rng() * (i + 1));
            const tmp = order[i];
            order[i] = order[j];
            order[j] = tmp;
          }
          for (let bStart = 0; bStart < combTotal; bStart += batchSize) {
            const bEnd = Math.min(bStart + batchSize, combTotal);
            const bs = bEnd - bStart;
            gW1.fill(0);
            gb1.fill(0);
            gW2.fill(0);

            for (let b = bStart; b < bEnd; b++) {
              const idx = order[b];
              const sp = combSparse[idx];
              const y = combY[idx];
              const lOff = idx * NUM_CLASSES;

              for (let j = 0; j < kNew; j++) {
                let s = newB1[j];
                const row = j * INPUT_DIM;
                for (let p = 0; p < sp.idx.length; p++) s += sp.val[p] * newW1[row + sp.idx[p]];
                hNew[j] = s > 0 ? s : 0;
              }
              let maxL = -Infinity;
              for (let c = 0; c < NUM_CLASSES; c++) {
                let s = baseLogits[lOff + c];
                const row = c * kNew;
                for (let j = 0; j < kNew; j++) s += hNew[j] * newW2[row + j];
                logits[c] = s;
                if (s > maxL) maxL = s;
              }
              let sumE = 0;
              for (let c = 0; c < NUM_CLASSES; c++) {
                const e = Math.exp(logits[c] - maxL);
                probs[c] = e;
                sumE += e;
              }
              dhNew.fill(0);
              for (let c = 0; c < NUM_CLASSES; c++) {
                const dl = probs[c] / sumE - (c === y ? 1 : 0);
                const row = c * kNew;
                for (let j = 0; j < kNew; j++) {
                  gW2[row + j] += dl * hNew[j];
                  dhNew[j] += dl * newW2[row + j];
                }
              }
              for (let j = 0; j < kNew; j++) {
                if (hNew[j] <= 0) continue;
                const dz = dhNew[j];
                gb1[j] += dz;
                const row = j * INPUT_DIM;
                for (let p = 0; p < sp.idx.length; p++) gW1[row + sp.idx[p]] += dz * sp.val[p];
              }
            }

            step++;
            const stepSize = (lr6 * Math.sqrt(1 - Math.pow(0.999, step))) / (1 - Math.pow(0.9, step));
            const invBs = 1.0 / bs;
            for (let i = 0; i < newW1.length; i++) {
              const g = gW1[i] * invBs + 1e-4 * newW1[i];
              mW1[i] = 0.9 * mW1[i] + 0.1 * g;
              vW1[i] = 0.999 * vW1[i] + 0.001 * g * g;
              newW1[i] -= (stepSize * mW1[i]) / (Math.sqrt(vW1[i]) + 1e-8);
            }
            for (let i = 0; i < newB1.length; i++) {
              const g = gb1[i] * invBs;
              mb1[i] = 0.9 * mb1[i] + 0.1 * g;
              vb1[i] = 0.999 * vb1[i] + 0.001 * g * g;
              newB1[i] -= (stepSize * mb1[i]) / (Math.sqrt(vb1[i]) + 1e-8);
            }
            for (let i = 0; i < newW2.length; i++) {
              const g = gW2[i] * invBs + 1e-4 * newW2[i];
              mW2[i] = 0.9 * mW2[i] + 0.1 * g;
              vW2[i] = 0.999 * vW2[i] + 0.001 * g * g;
              newW2[i] -= (stepSize * mW2[i]) / (Math.sqrt(vW2[i]) + 1e-8);
            }
          }
        }

        // Assemble expanded model (64 + kNew hidden neurons)
        const expDim = HIDDEN_DIM + kNew;
        const expW1 = new Float32Array(expDim * INPUT_DIM);
        expW1.set(patient.W1, 0);
        expW1.set(newW1, HIDDEN_DIM * INPUT_DIM);
        const expB1 = new Float32Array(expDim);
        expB1.set(patient.b1, 0);
        expB1.set(newB1, HIDDEN_DIM);
        const expW2 = new Float32Array(NUM_CLASSES * expDim);
        for (let c = 0; c < NUM_CLASSES; c++) {
          expW2.set(patient.W2.subarray(c * HIDDEN_DIM, (c + 1) * HIDDEN_DIM), c * expDim);
          expW2.set(newW2.subarray(c * kNew, (c + 1) * kNew), c * expDim + HIDDEN_DIM);
        }
        const expModel = { W1: expW1, b1: expB1, W2: expW2, b2: patient.b2, hiddenDim: expDim };
        const timeSec = (performance.now() - t0) / 1000;
        const famEval = evaluateSparseModel(expModel, testDistortedSparse[fam], testCleanY, a0TestMasks[fam]);
        const cleanEval = evaluateSparseModel(expModel, testCleanSparse, testCleanY, a0TestMasks.clean);

        a6Results[fam][String(kNew)][initMode] = {
          addedParameters: kNew * (INPUT_DIM + 1 + NUM_CLASSES),
          timeSec,
          family: famEval,
          clean: cleanEval,
        };
      }
      console.log(
        `  A6 ${fam.padEnd(6)} k=${String(kNew).padStart(2)} | rand=${(a6Results[fam][String(kNew)].random.family.accuracy * 100).toFixed(2)}% | proto=${(a6Results[fam][String(kNew)].prototype.family.accuracy * 100).toFixed(2)}% (clean ${(a6Results[fam][String(kNew)].prototype.clean.accuracy * 100).toFixed(2)}%)`
      );
    }
  }

  // --- STEP 5: A8 Non-digits / OOD Detection ---
  console.log('8. Running A8 (OOD Rejection: MaxProb, Energy, 11th Class trained on noise)...');
  const oodNoiseVal = generateOodNoiseSet(1000, 9001);
  const oodNoiseTest = generateOodNoiseSet(1000, 9002);
  const oodScribbleVal = generateOodScribbleSet(1000, 9101);
  const oodScribbleTest = generateOodScribbleSet(1000, 9102);
  const oodFashionVal = fashionAllX.subarray(0, 1000 * INPUT_DIM);
  const oodFashionTest = fashionAllX.subarray(1000 * INPUT_DIM, 2000 * INPUT_DIM);

  const scoreBaseModelOod = (x: Float32Array, count: number) => {
    const maxProbs: number[] = [];
    const energies: number[] = [];
    const preds: number[] = [];
    const h = new Float32Array(HIDDEN_DIM);
    const logits = new Float64Array(NUM_CLASSES);
    for (let idx = 0; idx < count; idx++) {
      const off = idx * INPUT_DIM;
      for (let j = 0; j < HIDDEN_DIM; j++) {
        let s = patient.b1[j];
        const row = j * INPUT_DIM;
        for (let i = 0; i < INPUT_DIM; i++) {
          const xi = x[off + i];
          if (xi !== 0) s += xi * patient.W1[row + i];
        }
        h[j] = s > 0 ? s : 0;
      }
      let maxL = -Infinity;
      let bestK = 0;
      for (let k = 0; k < NUM_CLASSES; k++) {
        let s = patient.b2[k];
        const row = k * HIDDEN_DIM;
        for (let j = 0; j < HIDDEN_DIM; j++) s += h[j] * patient.W2[row + j];
        logits[k] = s;
        if (s > maxL) {
          maxL = s;
          bestK = k;
        }
      }
      let sumE = 0;
      for (let k = 0; k < NUM_CLASSES; k++) sumE += Math.exp(logits[k] - maxL);
      const lse = maxL + Math.log(sumE);
      maxProbs.push(Math.exp(maxL - lse));
      energies.push(lse); // Higher logsumexp = more confident in-distribution
      preds.push(bestK);
    }
    return { maxProbs, energies, preds };
  };

  // Train 11-class head (784 -> 64 -> 11) on replay_clean (0..9) + ood_noise_val (class 10) ONLY
  // Keep W1, b1 frozen; fine-tune 11-class W2_11, b2_11 on replayH + oodNoiseValH
  const oodNoiseValH = computeHiddenFeatures(patient, oodNoiseVal, 1000);
  const w2_11 = new Float32Array(11 * HIDDEN_DIM);
  w2_11.set(patient.W2, 0);
  const b2_11 = new Float32Array(11);
  b2_11.set(patient.b2, 0);
  const mW2_11 = new Float32Array(w2_11.length);
  const vW2_11 = new Float32Array(w2_11.length);
  const mb2_11 = new Float32Array(11);
  const vb2_11 = new Float32Array(11);
  const gW2_11 = new Float32Array(w2_11.length);
  const gb2_11 = new Float32Array(11);
  const train11H = new Float32Array(2000 * HIDDEN_DIM);
  train11H.set(replayH, 0);
  train11H.set(oodNoiseValH, 1000 * HIDDEN_DIM);
  const train11Y = new Uint8Array(2000);
  train11Y.set(replayY, 0);
  train11Y.fill(10, 1000, 2000);

  const rng11 = mulberry32(8080);
  const order11 = new Int32Array(2000);
  for (let i = 0; i < 2000; i++) order11[i] = i;
  let step11 = 0;
  for (let ep = 0; ep < 30; ep++) {
    for (let i = 1999; i > 0; i--) {
      const j = Math.floor(rng11() * (i + 1));
      const tmp = order11[i];
      order11[i] = order11[j];
      order11[j] = tmp;
    }
    for (let bStart = 0; bStart < 2000; bStart += 64) {
      const bEnd = Math.min(bStart + 64, 2000);
      const bs = bEnd - bStart;
      gW2_11.fill(0);
      gb2_11.fill(0);
      const logits11 = new Float64Array(11);
      const probs11 = new Float64Array(11);
      for (let b = bStart; b < bEnd; b++) {
        const idx = order11[b];
        const hOff = idx * HIDDEN_DIM;
        const y = train11Y[idx];
        let maxL = -Infinity;
        for (let k = 0; k < 11; k++) {
          let s = b2_11[k];
          const row = k * HIDDEN_DIM;
          for (let j = 0; j < HIDDEN_DIM; j++) s += train11H[hOff + j] * w2_11[row + j];
          logits11[k] = s;
          if (s > maxL) maxL = s;
        }
        let sumE = 0;
        for (let k = 0; k < 11; k++) {
          const e = Math.exp(logits11[k] - maxL);
          probs11[k] = e;
          sumE += e;
        }
        for (let k = 0; k < 11; k++) {
          const dl = probs11[k] / sumE - (k === y ? 1 : 0);
          gb2_11[k] += dl;
          const row = k * HIDDEN_DIM;
          for (let j = 0; j < HIDDEN_DIM; j++) gW2_11[row + j] += dl * train11H[hOff + j];
        }
      }
      step11++;
      const ss = (0.01 * Math.sqrt(1 - Math.pow(0.999, step11))) / (1 - Math.pow(0.9, step11));
      for (let i = 0; i < w2_11.length; i++) {
        const g = gW2_11[i] / bs + 1e-4 * w2_11[i];
        mW2_11[i] = 0.9 * mW2_11[i] + 0.1 * g;
        vW2_11[i] = 0.999 * vW2_11[i] + 0.001 * g * g;
        w2_11[i] -= (ss * mW2_11[i]) / (Math.sqrt(vW2_11[i]) + 1e-8);
      }
      for (let i = 0; i < 11; i++) {
        const g = gb2_11[i] / bs;
        mb2_11[i] = 0.9 * mb2_11[i] + 0.1 * g;
        vb2_11[i] = 0.999 * vb2_11[i] + 0.001 * g * g;
        b2_11[i] -= (ss * mb2_11[i]) / (Math.sqrt(vb2_11[i]) + 1e-8);
      }
    }
  }

  const score11Class = (x: Float32Array, count: number) => {
    const idScores: number[] = [];
    const preds: number[] = [];
    const h = new Float32Array(HIDDEN_DIM);
    const logits11 = new Float64Array(11);
    for (let idx = 0; idx < count; idx++) {
      const off = idx * INPUT_DIM;
      for (let j = 0; j < HIDDEN_DIM; j++) {
        let s = patient.b1[j];
        const row = j * INPUT_DIM;
        for (let i = 0; i < INPUT_DIM; i++) {
          const xi = x[off + i];
          if (xi !== 0) s += xi * patient.W1[row + i];
        }
        h[j] = s > 0 ? s : 0;
      }
      let maxL = -Infinity;
      let bestDigit = 0;
      let bestDigitL = -Infinity;
      for (let k = 0; k < 11; k++) {
        let s = b2_11[k];
        const row = k * HIDDEN_DIM;
        for (let j = 0; j < HIDDEN_DIM; j++) s += h[j] * w2_11[row + j];
        logits11[k] = s;
        if (s > maxL) maxL = s;
        if (k < 10 && s > bestDigitL) {
          bestDigitL = s;
          bestDigit = k;
        }
      }
      let sumE = 0;
      for (let k = 0; k < 11; k++) sumE += Math.exp(logits11[k] - maxL);
      const pOod = Math.exp(logits11[10] - maxL) / sumE;
      idScores.push(1 - pOod); // Higher = more likely a valid digit
      preds.push(bestDigit);
    }
    return { idScores, preds };
  };

  // Calibrate 95% TPR threshold strictly on val_clean
  const valIdBase = scoreBaseModelOod(valCleanX, VAL_COUNT);
  const valId11 = score11Class(valCleanX, VAL_COUNT);
  const quantile5 = (arr: number[]) => {
    const sorted = [...arr].sort((a, b) => a - b);
    return sorted[Math.floor(0.05 * sorted.length)];
  };
  const thrMaxProb = quantile5(valIdBase.maxProbs);
  const thrEnergy = quantile5(valIdBase.energies);
  const thrClass11 = quantile5(valId11.idScores);

  // Evaluate once on test_clean + ood_noise_test + ood_scribble_test + ood_fashion_test
  const testIdBase = scoreBaseModelOod(testCleanX, 10000);
  const testId11 = score11Class(testCleanX, 10000);
  const oodTestSets = {
    noise: oodNoiseTest,
    scribble: oodScribbleTest,
    fashion: oodFashionTest,
  };

  const evaluateOodDetector = (
    name: string,
    idScores: number[],
    idPreds: number[],
    threshold: number,
    getOodScores: (x: Float32Array) => number[]
  ) => {
    let acceptedId = 0;
    let acceptedCorrect = 0;
    for (let i = 0; i < 10000; i++) {
      if (idScores[i] >= threshold) {
        acceptedId++;
        if (idPreds[i] === testCleanY[i]) acceptedCorrect++;
      }
    }
    const perOod: Record<string, any> = {};
    for (const [oodName, oodX] of Object.entries(oodTestSets)) {
      const oodScores = getOodScores(oodX);
      const falseAccept = oodScores.filter((s) => s >= threshold).length;
      perOod[oodName] = {
        auroc: aurocFromScores(idScores, oodScores),
        fprAt95Tpr: falseAccept / 1000,
        fprWilson95: wilsonCI(falseAccept, 1000),
      };
    }
    console.log(
      `  A8 ${name.padEnd(11)} | thr=${threshold.toFixed(3)} | ID acc@95=${((acceptedCorrect / acceptedId) * 100).toFixed(2)}% | AUROC noise=${perOod.noise.auroc.toFixed(3)}, scribble=${perOod.scribble.auroc.toFixed(3)}, fashion=${perOod.fashion.auroc.toFixed(3)}`
    );
    return {
      method: name,
      threshold,
      idTprOnTest: acceptedId / 10000,
      acceptedDigitAccuracy: acceptedCorrect / acceptedId,
      acceptedDigitAccuracyWilson95: wilsonCI(acceptedCorrect, acceptedId),
      ood: perOod,
    };
  };

  const a8Results = {
    calibrationSource: 'val_clean (n=5000) for 95% TPR threshold; 11th class trained only on replay_clean + ood_noise_val',
    detectors: {
      max_prob: evaluateOodDetector(
        'max_prob',
        testIdBase.maxProbs,
        testIdBase.preds,
        thrMaxProb,
        (x) => scoreBaseModelOod(x, 1000).maxProbs
      ),
      energy: evaluateOodDetector(
        'energy',
        testIdBase.energies,
        testIdBase.preds,
        thrEnergy,
        (x) => scoreBaseModelOod(x, 1000).energies
      ),
      class_11_noise_trained: evaluateOodDetector(
        'class_11',
        testId11.idScores,
        testId11.preds,
        thrClass11,
        (x) => score11Class(x, 1000).idScores
      ),
    },
  };

  // --- Export showcase states to public/weights & update public/manifest.json ---
  console.log('9. Exporting repaired state weights and updating manifest.json + results.json + report.md...');
  const manifestPath = path.join(root, 'public', 'manifest.json');
  const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf-8'));

  const expA1N = exportStateWeightsFile(root, 'a1_narrow_w2', 'a1_narrow_w2.json', patient, showcaseA1Narrow!);
  const expA2N = exportStateWeightsFile(root, 'a2_narrow_all', 'a2_narrow_all.json', patient, showcaseA2Narrow!);
  const expA5N = exportStateWeightsFile(root, 'a5b_narrow_50', 'a5b_narrow_50.json', patient, showcaseA5bNarrow50!);
  const expA1T = exportStateWeightsFile(root, 'a1_thick_w2', 'a1_thick_w2.json', patient, showcaseA1Thick!);
  const expA5T = exportStateWeightsFile(root, 'a5b_thick_50', 'a5b_thick_50.json', patient, showcaseA5bThick50!);

  const baselineState = manifest.states[0];
  manifest.generatedAt = new Date().toISOString();
  manifest.states = [
    baselineState,
    {
      id: 'a1_narrow_w2',
      slotOrder: 1,
      available: true,
      labels: {
        en: 'A1: W2,b2 (narrow)',
        ru: 'A1: W2,b2 (narrow)',
        uk: 'A1: W2,b2 (narrow)',
      },
      method: {
        en: 'Output-head repair (W2, b2) on R_narrow (n=1000) + replay',
        ru: 'Ремонт выходного слоя (W2, b2) на R_narrow (n=1000) + replay',
        uk: 'Ремонт вихідного шару (W2, b2) на R_narrow (n=1000) + replay',
      },
      weightsFile: expA1N.weightsFile,
      weightsSizeBytes: expA1N.weightsSizeBytes,
      weightsSha256: expA1N.weightsSha256,
      changedWeightsCount: expA1N.changedWeightsCount,
      diff: { changedSynapsesW2: expA1N.changedSynapsesW2 },
      cost: {
        wallTimeSeconds: Number(repairGrid.narrow['1000'].A1.seed0.timeSec.toFixed(3)),
        hardware: os.cpus()[0]?.model ?? 'CPU',
        runtime: `Node.js ${process.version}`,
        trainFlopsEstimate: 6 * 650 * 2000 * 30,
        inferenceFlopsPerSample: 101632,
        peakMemoryBytes: process.memoryUsage().rss,
      },
      metrics: {
        mnist_val: null,
        mnist_test: {
          ...evaluateHeadFromHidden(showcaseA1Narrow!, testCleanH, testCleanY),
          confusionMatrix: baselineState.metrics.mnist_test.confusionMatrix,
        },
        repair_R: null,
        blind_B: null,
        fonts_F: null,
      },
    },
    {
      id: 'a5b_narrow_50',
      slotOrder: 2,
      available: true,
      labels: {
        en: 'A5b: Sparse-50 (narrow)',
        ru: 'A5b: 50 весов (narrow)',
        uk: 'A5b: 50 ваг (narrow)',
      },
      method: {
        en: 'Sparse gradient-guided repair (50 W2 synapses) on R_narrow + replay',
        ru: 'Точечный ремонт (50 синапсов W2) на R_narrow + replay',
        uk: 'Точковий ремонт (50 синапсів W2) на R_narrow + replay',
      },
      weightsFile: expA5N.weightsFile,
      weightsSizeBytes: expA5N.weightsSizeBytes,
      weightsSha256: expA5N.weightsSha256,
      changedWeightsCount: expA5N.changedWeightsCount,
      diff: { changedSynapsesW2: expA5N.changedSynapsesW2 },
      cost: {
        wallTimeSeconds: Number(a5Results.narrow['50'].A5b.run0.timeSec.toFixed(3)),
        hardware: os.cpus()[0]?.model ?? 'CPU',
        runtime: `Node.js ${process.version}`,
        trainFlopsEstimate: 6 * 50 * 2000 * 60,
        inferenceFlopsPerSample: 101632,
        peakMemoryBytes: process.memoryUsage().rss,
      },
      metrics: {
        mnist_val: null,
        mnist_test: {
          ...evaluateHeadFromHidden(showcaseA5bNarrow50!, testCleanH, testCleanY),
          confusionMatrix: baselineState.metrics.mnist_test.confusionMatrix,
        },
        repair_R: null,
        blind_B: null,
        fonts_F: null,
      },
    },
    {
      id: 'a2_narrow_all',
      slotOrder: 3,
      available: true,
      labels: {
        en: 'A2: Fine-tune (narrow)',
        ru: 'A2: Дообучение (narrow)',
        uk: 'A2: Донавчання (narrow)',
      },
      method: {
        en: 'Full-network fine-tuning (50,890 params) on R_narrow (n=1000) + replay',
        ru: 'Полное дообучение (50 890 параметров) на R_narrow (n=1000) + replay',
        uk: 'Повне донавчання (50 890 параметрів) на R_narrow (n=1000) + replay',
      },
      weightsFile: expA2N.weightsFile,
      weightsSizeBytes: expA2N.weightsSizeBytes,
      weightsSha256: expA2N.weightsSha256,
      changedWeightsCount: expA2N.changedWeightsCount,
      diff: { changedSynapsesW2: expA2N.changedSynapsesW2 },
      cost: {
        wallTimeSeconds: Number(repairGrid.narrow['1000'].A2.seed0.timeSec.toFixed(3)),
        hardware: os.cpus()[0]?.model ?? 'CPU',
        runtime: `Node.js ${process.version}`,
        trainFlopsEstimate: 6 * 50890 * 2000 * 18,
        inferenceFlopsPerSample: 101632,
        peakMemoryBytes: process.memoryUsage().rss,
      },
      metrics: {
        mnist_val: null,
        mnist_test: {
          ...evaluateSparseModel(showcaseA2Narrow!, testCleanSparse, testCleanY),
          confusionMatrix: baselineState.metrics.mnist_test.confusionMatrix,
        },
        repair_R: null,
        blind_B: null,
        fonts_F: null,
      },
    },
    {
      id: 'a1_thick_w2',
      slotOrder: 4,
      available: true,
      labels: {
        en: 'A1: W2,b2 (thick)',
        ru: 'A1: W2,b2 (thick)',
        uk: 'A1: W2,b2 (thick)',
      },
      method: {
        en: 'Output-head repair (W2, b2) on R_thick (n=1000) + replay',
        ru: 'Ремонт выходного слоя (W2, b2) на R_thick (n=1000) + replay',
        uk: 'Ремонт вихідного шару (W2, b2) на R_thick (n=1000) + replay',
      },
      weightsFile: expA1T.weightsFile,
      weightsSizeBytes: expA1T.weightsSizeBytes,
      weightsSha256: expA1T.weightsSha256,
      changedWeightsCount: expA1T.changedWeightsCount,
      diff: { changedSynapsesW2: expA1T.changedSynapsesW2 },
      cost: null,
      metrics: null,
    },
    {
      id: 'a5b_thick_50',
      slotOrder: 5,
      available: true,
      labels: {
        en: 'A5b: Sparse-50 (thick)',
        ru: 'A5b: 50 весов (thick)',
        uk: 'A5b: 50 ваг (thick)',
      },
      method: {
        en: 'Sparse gradient-guided repair (50 W2 synapses) on R_thick + replay',
        ru: 'Точечный ремонт (50 синапсов W2) на R_thick + replay',
        uk: 'Точковий ремонт (50 синапсів W2) на R_thick + replay',
      },
      weightsFile: expA5T.weightsFile,
      weightsSizeBytes: expA5T.weightsSizeBytes,
      weightsSha256: expA5T.weightsSha256,
      changedWeightsCount: expA5T.changedWeightsCount,
      diff: { changedSynapsesW2: expA5T.changedSynapsesW2 },
      cost: null,
      metrics: null,
    },
    {
      id: 'cwsr',
      slotOrder: 6,
      available: false,
      labels: {
        en: 'CWSR Method',
        ru: 'Метод CWSR',
        uk: 'Метод CWSR',
      },
      method: null,
      weightsFile: null,
      weightsSizeBytes: null,
      weightsSha256: null,
      changedWeightsCount: null,
      diff: null,
      cost: null,
      metrics: null,
    },
  ];
  fs.writeFileSync(manifestPath, JSON.stringify(manifest, null, 2), 'utf-8');

  const totalSec = (performance.now() - globalStart) / 1000;
  const fullResults = {
    schemaVersion: '1.1',
    generatedAt: new Date().toISOString(),
    patientModel: {
      id: 'mlp-784-64-10',
      parameters: 50890,
      testCleanAccuracy: a0Clean.accuracy,
      testCleanWilson95: a0Clean.wilson95,
    },
    runtime: {
      nodeVersion: process.version,
      totalWallTimeSeconds: Number(totalSec.toFixed(2)),
      peakRssBytes: process.memoryUsage().rss,
    },
    valTuning: {
      selectedA1Lr: bestA1Lr,
      selectedA2Lr: bestA2Lr,
      sweepA1: valSweepA1,
      sweepA2: valSweepA2,
    },
    breakageCurves: breakage,
    repairGrid,
    a7Scratch: a7Results,
    a5Sparse: a5Results,
    a6Expand: a6Results,
    a8Ood: a8Results,
  };

  const resultsJson = JSON.stringify(fullResults, null, 2);
  fs.writeFileSync(path.join(root, 'public', 'results.json'), resultsJson, 'utf-8');
  fs.writeFileSync(path.join(root, 'results.json'), resultsJson, 'utf-8');
  fs.writeFileSync(path.join(root, 'experiment', 'a5_log.md'), a5LogLines.join('\n') + '\n', 'utf-8');

  console.log(`\nALL EXPERIMENTS COMPLETE in ${totalSec.toFixed(2)}s! Saved public/results.json, results.json, manifest.json, and a5_log.md.`);
}

main();
