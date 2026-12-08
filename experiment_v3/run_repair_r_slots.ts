import 'dotenv/config';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import zlib from 'node:zlib';
import { GoogleGenAI, ThinkingLevel, Type } from '@google/genai';
import {
  cloneCnnWeights,
  CNN_OOD_CLASS,
  createForwardScratch,
  CnnWeightsPayload,
  DecodedCnnWeights,
  decodeCnnWeightsPayload,
  encodeCnnWeightsPayload,
  forwardCnnBackbone,
} from '../src/lib/cnn64.ts';
import { upsample28To64 } from '../src/lib/preprocess64.ts';
import {
  applyDistortion64,
  generateAugmentedDigit64,
  generateOodSample64,
  mulberry32,
} from '../experiment_v2/distortions64.ts';
import {
  accumulateBackpropSingle,
  CnnAdamOptimizer,
  createCnnGradBuffers,
  createCnnTrainScratch,
  zeroGradBuffers,
} from '../train_v2/cnn64_trainer.ts';

interface RawRepairSample {
  id: string;
  createdAt: string;
  stateId: string;
  trueLabel: number;
  predictedLabel: number;
  probabilities: number[];
  input64x64: number[];
}

interface RepairSetFile {
  count: number;
  mismatches: number;
  collectSlotSamples?: Record<string, string>;
  samples: RawRepairSample[];
}

interface TaggedRepairSample {
  id: string;
  slotId: string | null;
  block: 'b1' | 'b2' | 'b3' | 'b4' | 'manual';
  variant: number | null;
  trueLabel: number;
  x64: Float32Array;
}

function readIdxImages(gzPath: string): Float32Array {
  const buf = zlib.gunzipSync(fs.readFileSync(gzPath));
  const count = buf.readUInt32BE(4);
  const rows = buf.readUInt32BE(8);
  const cols = buf.readUInt32BE(12);
  const pixels = count * rows * cols;
  const data = new Float32Array(pixels);
  for (let i = 0; i < pixels; i++) data[i] = buf[16 + i] / 255.0;
  return data;
}

function readIdxLabels(gzPath: string): Uint8Array {
  const buf = zlib.gunzipSync(fs.readFileSync(gzPath));
  const count = buf.readUInt32BE(4);
  return new Uint8Array(buf.subarray(8, 8 + count));
}

function wilsonCI(correct: number, total: number, z = 1.959963984540054): [number, number] {
  if (total <= 0) return [0, 0];
  const p = correct / total;
  const z2 = z * z;
  const denom = 1 + z2 / total;
  const center = (p + z2 / (2 * total)) / denom;
  const margin = (z * Math.sqrt((p * (1 - p)) / total + z2 / (4 * total * total))) / denom;
  return [Math.max(0, center - margin), Math.min(1, center + margin)];
}

function logGamma(z: number): number {
  const g = 7;
  const p = [
    0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
    -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6,
    1.5056327351493116e-7,
  ];
  if (z < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGamma(1 - z);
  z -= 1;
  let x = p[0];
  for (let i = 1; i < g + 2; i++) x += p[i] / (z + i);
  const t = z + g + 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
}

function regularizedGammaQ(a: number, x: number): number {
  if (x <= 0) return 1;
  if (x < a + 1) {
    let ap = a;
    let del = 1 / a;
    let sum = del;
    for (let n = 1; n <= 200; n++) {
      ap += 1;
      del *= x / ap;
      sum += del;
      if (Math.abs(del) < Math.abs(sum) * 1e-12) break;
    }
    return 1 - sum * Math.exp(-x + a * Math.log(x) - logGamma(a));
  }
  let b = x + 1 - a;
  let c = 1 / 1e-30;
  let d = 1 / b;
  let h = d;
  for (let i = 1; i <= 200; i++) {
    const an = -i * (i - a);
    b += 2;
    d = an * d + b;
    if (Math.abs(d) < 1e-30) d = 1e-30;
    c = b + an / c;
    if (Math.abs(c) < 1e-30) c = 1e-30;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < 1e-12) break;
  }
  return Math.exp(-x + a * Math.log(x) - logGamma(a)) * h;
}

function mcnemarExactP(b: number, c: number): number {
  const n = b + c;
  if (n === 0) return 1;
  if (n > 80) {
    const chi2 = (Math.abs(b - c) - 1) ** 2 / n;
    return regularizedGammaQ(0.5, chi2 / 2);
  }
  const k = Math.min(b, c);
  let sum = 0;
  const logHalf = -n * Math.LN2;
  const lfN = logGamma(n + 1);
  for (let i = 0; i <= k; i++) {
    sum += Math.exp(lfN - logGamma(i + 1) - logGamma(n - i + 1) + logHalf);
  }
  return Math.min(1, 2 * sum);
}

function extractBackboneCache(
  w: DecodedCnnWeights,
  x64: Float32Array,
  count: number,
  capturePooled = false
): { H: Float32Array; P?: Float32Array } {
  const sc = createForwardScratch(w.c1Channels, w.c2Channels, w.c3Channels);
  const H = new Float32Array(count * w.hiddenDim);
  const P = capturePooled ? new Float32Array(count * w.pooledDim) : undefined;
  const tmpH = new Float32Array(w.hiddenDim);
  for (let i = 0; i < count; i++) {
    forwardCnnBackbone(x64, i * 4096, w, sc, tmpH);
    H.set(tmpH, i * w.hiddenDim);
    if (P) P.set(sc.p3, i * w.pooledDim);
  }
  return { H, P };
}

function evaluateHead(
  headW: Float32Array,
  headb: Float32Array,
  hiddenDim: number,
  numClasses: number,
  H: Float32Array,
  y: Uint8Array,
  count: number,
  baseMask?: Uint8Array,
  returnMask = false
) {
  let correct = 0;
  let totalLoss = 0;
  let flipsFixed = 0;
  let flipsBroken = 0;
  const mask = returnMask ? new Uint8Array(count) : undefined;
  const preds = new Uint8Array(count);
  const logits = new Float64Array(numClasses);
  const confusionMatrix: number[][] = Array.from({ length: numClasses }, () =>
    new Array(numClasses).fill(0)
  );

  for (let i = 0; i < count; i++) {
    const hOff = i * hiddenDim;
    let maxL = -Infinity;
    let pred = 0;
    for (let k = 0; k < numClasses; k++) {
      let s = headb[k];
      const row = k * hiddenDim;
      for (let j = 0; j < hiddenDim; j++) s += H[hOff + j] * headW[row + j];
      logits[k] = s;
      if (s > maxL) {
        maxL = s;
        pred = k;
      }
    }
    preds[i] = pred;
    let sumExp = 0;
    for (let k = 0; k < numClasses; k++) sumExp += Math.exp(logits[k] - maxL);
    const label = y[i];
    totalLoss += maxL + Math.log(sumExp) - logits[label];
    confusionMatrix[label][pred]++;
    const ok = pred === label ? 1 : 0;
    if (mask) mask[i] = ok;
    if (ok) correct++;
    if (baseMask) {
      if (baseMask[i] === 0 && ok === 1) flipsFixed++;
      if (baseMask[i] === 1 && ok === 0) flipsBroken++;
    }
  }

  return {
    n: count,
    correct,
    accuracy: count > 0 ? correct / count : 0,
    wilson95: wilsonCI(correct, count),
    loss: count > 0 ? totalLoss / count : 0,
    flipsFixed: baseMask ? flipsFixed : undefined,
    flipsBroken: baseMask ? flipsBroken : undefined,
    mcnemarP: baseMask ? mcnemarExactP(flipsFixed, flipsBroken) : undefined,
    confusionMatrix,
    mask,
    preds,
  };
}

function scoreTop1Ood(w: DecodedCnnWeights, x64: Float32Array, count: number): number {
  const H = extractBackboneCache(w, x64, count).H;
  let oodHits = 0;
  for (let i = 0; i < count; i++) {
    const off = i * w.hiddenDim;
    let maxL = -Infinity;
    let pred = 0;
    for (let k = 0; k < w.numClasses; k++) {
      let s = w.headb[k];
      const row = k * w.hiddenDim;
      for (let j = 0; j < w.hiddenDim; j++) s += H[off + j] * w.headW[row + j];
      if (s > maxL) {
        maxL = s;
        pred = k;
      }
    }
    if (pred === CNN_OOD_CLASS) oodHits++;
  }
  return oodHits / count;
}

function jacobiEigen(A_in: Float64Array, D: number) {
  const A = new Float64Array(A_in);
  const V = new Float64Array(D * D);
  for (let i = 0; i < D; i++) V[i * D + i] = 1;
  for (let sweep = 0; sweep < 40; sweep++) {
    let maxOff = 0;
    for (let p = 0; p < D; p++) {
      for (let q = p + 1; q < D; q++) {
        const apq = Math.abs(A[p * D + q]);
        if (apq > maxOff) maxOff = apq;
      }
    }
    if (maxOff < 1e-11) break;
    for (let p = 0; p < D; p++) {
      for (let q = p + 1; q < D; q++) {
        const apq = A[p * D + q];
        if (Math.abs(apq) < 1e-13) continue;
        const app = A[p * D + p];
        const aqq = A[q * D + q];
        const tau = (aqq - app) / (2 * apq);
        const t =
          tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;
        A[p * D + p] = app - t * apq;
        A[q * D + q] = aqq + t * apq;
        A[p * D + q] = 0;
        A[q * D + p] = 0;
        for (let r = 0; r < D; r++) {
          if (r === p || r === q) continue;
          const arp = A[r * D + p];
          const arq = A[r * D + q];
          A[r * D + p] = A[p * D + r] = c * arp - s * arq;
          A[r * D + q] = A[q * D + r] = s * arp + c * arq;
        }
        for (let r = 0; r < D; r++) {
          const vrp = V[r * D + p];
          const vrq = V[r * D + q];
          V[r * D + p] = c * vrp - s * vrq;
          V[r * D + q] = s * vrp + c * vrq;
        }
      }
    }
  }
  const vals = new Float64Array(D);
  for (let i = 0; i < D; i++) vals[i] = A[i * D + i];
  const order = Array.from({ length: D }, (_, i) => i).sort((a, b) => vals[b] - vals[a]);
  const sortedVals = new Float64Array(D);
  const sortedVecs = new Float64Array(D * D);
  for (let col = 0; col < D; col++) {
    const srcCol = order[col];
    sortedVals[col] = Math.max(0, vals[srcCol]);
    for (let r = 0; r < D; r++) sortedVecs[r * D + col] = V[r * D + srcCol];
  }
  return { vals: sortedVals, vecs: sortedVecs };
}

function solveLinearSystem(M_in: Float64Array, rhs_in: Float64Array, D: number): Float64Array {
  const M = new Float64Array(M_in);
  const rhs = new Float64Array(rhs_in);
  for (let col = 0; col < D; col++) {
    let pivRow = col;
    let best = Math.abs(M[col * D + col]);
    for (let r = col + 1; r < D; r++) {
      const v = Math.abs(M[r * D + col]);
      if (v > best) {
        best = v;
        pivRow = r;
      }
    }
    if (pivRow !== col) {
      for (let j = col; j < D; j++) {
        const tmp = M[col * D + j];
        M[col * D + j] = M[pivRow * D + j];
        M[pivRow * D + j] = tmp;
      }
      const tr = rhs[col];
      rhs[col] = rhs[pivRow];
      rhs[pivRow] = tr;
    }
    const diag = M[col * D + col];
    if (Math.abs(diag) < 1e-12) continue;
    for (let r = col + 1; r < D; r++) {
      const f = M[r * D + col] / diag;
      if (f === 0) continue;
      for (let j = col; j < D; j++) M[r * D + j] -= f * M[col * D + j];
      rhs[r] -= f * rhs[col];
    }
  }
  const x = new Float64Array(D);
  for (let i = D - 1; i >= 0; i--) {
    let s = rhs[i];
    for (let j = i + 1; j < D; j++) s -= M[i * D + j] * x[j];
    x[i] = Math.abs(M[i * D + i]) > 1e-12 ? s / M[i * D + i] : 0;
  }
  return x;
}

function invertSymMatrix(M_in: Float64Array, D: number): Float64Array {
  const inv = new Float64Array(D * D);
  const e = new Float64Array(D);
  for (let col = 0; col < D; col++) {
    e.fill(0);
    e[col] = 1;
    const x = solveLinearSystem(M_in, e, D);
    for (let r = 0; r < D; r++) inv[r * D + col] = x[r];
  }
  return inv;
}

function applyCwsrCnnPatch(opts: {
  headW0: Float32Array;
  headb0: Float32Array;
  hiddenDim: number;
  numClasses: number;
  H_nom: Float32Array;
  nNom: number;
  H_rep: Float32Array;
  y_rep: Uint8Array;
  nRep: number;
  nullKeepVarianceRatio: number;
  gamma: number;
  targetBoost: number;
}) {
  const t0 = performance.now();
  const {
    headW0,
    headb0,
    hiddenDim: D,
    numClasses: C,
    H_nom,
    nNom,
    H_rep,
    y_rep,
    nRep,
    nullKeepVarianceRatio,
    gamma,
    targetBoost,
  } = opts;

  const sigma = new Float64Array(D * D);
  for (let n = 0; n < nNom; n++) {
    const off = n * D;
    for (let i = 0; i < D; i++) {
      const hi = H_nom[off + i];
      if (hi === 0) continue;
      for (let j = i; j < D; j++) sigma[i * D + j] += hi * H_nom[off + j];
    }
  }
  for (let i = 0; i < D; i++) {
    for (let j = i; j < D; j++) {
      sigma[i * D + j] /= nNom;
      sigma[j * D + i] = sigma[i * D + j];
    }
  }
  const eig = jacobiEigen(sigma, D);
  let totalVar = 0;
  for (let i = 0; i < D; i++) totalVar += eig.vals[i];
  let cumVar = 0;
  let rPrin = 0;
  for (let i = 0; i < D - 1; i++) {
    cumVar += eig.vals[i];
    rPrin = i + 1;
    if (cumVar / Math.max(1e-12, totalVar) >= nullKeepVarianceRatio) break;
  }
  const Pperp = new Float64Array(D * D);
  for (let i = 0; i < D; i++) {
    for (let j = 0; j < D; j++) {
      let proj = 0;
      for (let r = 0; r < rPrin; r++) proj += eig.vecs[i * D + r] * eig.vecs[j * D + r];
      Pperp[i * D + j] = (i === j ? 1 : 0) - proj;
    }
  }

  const tailIndices: number[] = [];
  const dU_all = new Float64Array(C * nRep);
  const logits = new Float64Array(C);

  for (let n = 0; n < nRep; n++) {
    const off = n * D;
    const label = y_rep[n];
    let maxL = -Infinity;
    let maxOther = -Infinity;
    let pred = 0;
    for (let k = 0; k < C; k++) {
      let s = headb0[k];
      const row = k * D;
      for (let j = 0; j < D; j++) s += H_rep[off + j] * headW0[row + j];
      logits[k] = s;
      if (s > maxL) {
        maxL = s;
        pred = k;
      }
      if (k !== label && s > maxOther) maxOther = s;
    }
    const margin = logits[label] - maxOther;
    if (pred !== label || margin < 1.0) {
      const mIdx = tailIndices.length;
      tailIndices.push(n);
      const targetPos = Math.max(logits[label], maxOther + targetBoost);
      dU_all[label * nRep + mIdx] = targetPos - logits[label];
      for (let k = 0; k < C; k++) {
        if (k === label) continue;
        if (logits[k] > targetPos - targetBoost) {
          dU_all[k * nRep + mIdx] = targetPos - targetBoost - logits[k];
        }
      }
    }
  }

  const M = tailIndices.length;
  const headW_new = new Float32Array(headW0);
  if (M === 0) {
    return {
      headW_new,
      headb_new: new Float32Array(headb0),
      rPrin,
      tailCount: 0,
      changedWeights: 0,
      timeMs: Number((performance.now() - t0).toFixed(2)),
    };
  }

  const PH = new Float64Array(D * M);
  for (let i = 0; i < D; i++) {
    for (let m = 0; m < M; m++) {
      const hOff = tailIndices[m] * D;
      let s = 0;
      for (let r = 0; r < D; r++) s += Pperp[i * D + r] * H_rep[hOff + r];
      PH[i * M + m] = s;
    }
  }
  const Scov = new Float64Array(D * D);
  for (let i = 0; i < D; i++) {
    Scov[i * D + i] = gamma;
    for (let j = i; j < D; j++) {
      let s = 0;
      for (let m = 0; m < M; m++) s += PH[i * M + m] * PH[j * M + m];
      Scov[i * D + j] += s;
      if (i !== j) Scov[j * D + i] += s;
    }
  }
  const Sinv = invertSymMatrix(Scov, D);
  const SinvP = new Float64Array(D * D);
  for (let i = 0; i < D; i++) {
    for (let j = 0; j < D; j++) {
      let s = 0;
      for (let r = 0; r < D; r++) s += Sinv[i * D + r] * Pperp[r * D + j];
      SinvP[i * D + j] = s;
    }
  }
  const B = new Float64Array(D * D);
  for (let i = 0; i < D; i++) {
    for (let j = 0; j < D; j++) {
      let s = 0;
      for (let r = 0; r < D; r++) s += Pperp[i * D + r] * SinvP[r * D + j];
      B[i * D + j] = s;
    }
  }

  const Gtail = new Float64Array(C * D);
  for (let k = 0; k < C; k++) {
    for (let m = 0; m < M; m++) {
      const du = dU_all[k * nRep + m];
      if (du === 0) continue;
      const hOff = tailIndices[m] * D;
      for (let j = 0; j < D; j++) Gtail[k * D + j] += du * H_rep[hOff + j];
    }
  }

  const dW_full = new Float64Array(C * D);
  for (let k = 0; k < C; k++) {
    for (let j = 0; j < D; j++) {
      let s = 0;
      for (let r = 0; r < D; r++) s += Gtail[k * D + r] * B[r * D + j];
      dW_full[k * D + j] = s;
    }
  }

  let changedWeights = 0;
  for (let i = 0; i < C * D; i++) {
    headW_new[i] += dW_full[i];
    if (Math.abs(dW_full[i]) > 1e-6) changedWeights++;
  }

  return {
    headW_new,
    headb_new: new Float32Array(headb0),
    rPrin,
    tailCount: M,
    changedWeights,
    timeMs: Number((performance.now() - t0).toFixed(2)),
  };
}

function jitterSample64(src: Float32Array, rng: () => number): Float32Array {
  const out = new Float32Array(4096);
  const dx = (rng() - 0.5) * 4.0; // ±2px
  const dy = (rng() - 0.5) * 4.0;
  const ang = ((rng() - 0.5) * 8 * Math.PI) / 180; // ±4 deg
  const scale = 0.94 + rng() * 0.12;
  const gain = 0.90 + rng() * 0.18;
  const cos = Math.cos(ang);
  const sin = Math.sin(ang);

  for (let y = 0; y < 64; y++) {
    for (let x = 0; x < 64; x++) {
      const cx = (x - 31.5 - dx) / scale;
      const cy = (y - 31.5 - dy) / scale;
      const sx = 31.5 + cx * cos + cy * sin;
      const sy = 31.5 - cx * sin + cy * cos;
      const x0 = Math.floor(sx);
      const y0 = Math.floor(sy);
      let v = 0;
      if (x0 >= 0 && x0 < 63 && y0 >= 0 && y0 < 63) {
        const fx = sx - x0;
        const fy = sy - y0;
        const v00 = src[y0 * 64 + x0];
        const v10 = src[y0 * 64 + x0 + 1];
        const v01 = src[(y0 + 1) * 64 + x0];
        const v11 = src[(y0 + 1) * 64 + x0 + 1];
        v =
          (v00 * (1 - fx) + v10 * fx) * (1 - fy) +
          (v01 * (1 - fx) + v11 * fx) * fy;
      }
      out[y * 64 + x] = Math.max(0, Math.min(1, v * gain));
    }
  }
  return out;
}

function buildAugmentedTrainBatch(samples: TaggedRepairSample[], copiesPerSample: number, seed: number) {
  const rng = mulberry32(seed);
  const total = samples.length * copiesPerSample;
  const X = new Float32Array(total * 4096);
  const Y = new Uint8Array(total);
  let ptr = 0;
  for (const s of samples) {
    for (let c = 0; c < copiesPerSample; c++) {
      const img = c < 2 ? s.x64 : jitterSample64(s.x64, rng);
      X.set(img, ptr * 4096);
      Y[ptr] = s.trueLabel;
      ptr++;
    }
  }
  return { X, Y, count: total };
}

function splitRepairSetR(raw: RepairSetFile): {
  rTrain: TaggedRepairSample[];
  rTest: TaggedRepairSample[];
} {
  const slotById = new Map<string, string>();
  if (raw.collectSlotSamples) {
    for (const [slotId, sId] of Object.entries(raw.collectSlotSamples)) {
      slotById.set(sId, slotId);
    }
  }

  const rTrain: TaggedRepairSample[] = [];
  const rTest: TaggedRepairSample[] = [];
  let manualOodAssignedToTrain = false;

  for (const s of raw.samples) {
    const slotId = slotById.get(s.id) ?? null;
    const x64 = Float32Array.from(s.input64x64);
    let block: TaggedRepairSample['block'] = 'manual';
    let variant: number | null = null;
    if (slotId) {
      const parts = slotId.split('-');
      const blk = parts[0];
      if (blk === 'b1' || blk === 'b2' || blk === 'b3' || blk === 'b4') block = blk;
      const vNum = Number(parts[2]);
      if (Number.isFinite(vNum)) variant = vNum;
    }

    const tagged: TaggedRepairSample = {
      id: s.id,
      slotId,
      block,
      variant,
      trueLabel: s.trueLabel,
      x64,
    };

    if (slotId) {
      if (slotId === 'b1-ood-1' || slotId === 'b2-ood-1') {
        rTrain.push(tagged);
      } else if (slotId === 'b3-ood-1') {
        rTest.push(tagged);
      } else if (variant === 1 || variant === 2) {
        rTrain.push(tagged);
      } else {
        // variant === 3 -> strictly held-out R_test
        rTest.push(tagged);
      }
    } else {
      // manual samples: put 1 manual OOD in R_train so all OOD classes are represented, rest in R_test
      if (s.trueLabel === CNN_OOD_CLASS && !manualOodAssignedToTrain) {
        manualOodAssignedToTrain = true;
        rTrain.push(tagged);
      } else {
        rTest.push(tagged);
      }
    }
  }

  return { rTrain, rTest };
}

function samplesToArrays(samples: TaggedRepairSample[]): { X: Float32Array; Y: Uint8Array } {
  const X = new Float32Array(samples.length * 4096);
  const Y = new Uint8Array(samples.length);
  for (let i = 0; i < samples.length; i++) {
    X.set(samples[i].x64, i * 4096);
    Y[i] = samples[i].trueLabel;
  }
  return { X, Y };
}

function evaluatePerBlock(
  samples: TaggedRepairSample[],
  preds: Uint8Array
): Record<string, { n: number; correct: number; accuracy: number }> {
  const out: Record<string, { n: number; correct: number; accuracy: number }> = {};
  for (const blk of ['b1', 'b2', 'b3', 'b4', 'manual']) {
    out[blk] = { n: 0, correct: 0, accuracy: 0 };
  }
  for (let i = 0; i < samples.length; i++) {
    const blk = samples[i].block;
    out[blk].n++;
    if (preds[i] === samples[i].trueLabel) out[blk].correct++;
  }
  for (const blk of Object.keys(out)) {
    if (out[blk].n > 0) out[blk].accuracy = out[blk].correct / out[blk].n;
  }
  return out;
}

function trainSgdFullCnn(opts: {
  baseW: DecodedCnnWeights;
  name: string;
  rTrainSamples: TaggedRepairSample[];
  replayX: Float32Array;
  replayY: Uint8Array;
  replayTotal: number;
  copiesPerSample: number;
  epochs: number;
  lr: number;
  seed: number;
}) {
  const { baseW, name, rTrainSamples, replayX, replayY, replayTotal, copiesPerSample, epochs, lr, seed } = opts;
  const w = cloneCnnWeights(baseW, name);
  const augR = buildAugmentedTrainBatch(rTrainSamples, copiesPerSample, seed);
  const combCount = augR.count + replayTotal;
  const combX = new Float32Array(combCount * 4096);
  combX.set(augR.X, 0);
  combX.set(replayX, augR.count * 4096);
  const combY = new Uint8Array(combCount);
  combY.set(augR.Y, 0);
  combY.set(replayY, augR.count);

  const scTrain = createCnnTrainScratch(w.hiddenDim, 11, w.c1Channels, w.c2Channels, w.c3Channels);
  const gBuf = createCnnGradBuffers(w.hiddenDim, 11, w.c1Channels, w.c2Channels, w.c3Channels);
  const opt = new CnnAdamOptimizer(w.hiddenDim, 11, w.c1Channels, w.c2Channels, w.c3Channels);
  const rng = mulberry32(seed + 17);
  const order = new Int32Array(combCount);
  for (let i = 0; i < combCount; i++) order[i] = i;

  for (let ep = 0; ep < epochs; ep++) {
    for (let i = combCount - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = order[i];
      order[i] = order[j];
      order[j] = tmp;
    }
    for (let start = 0; start < combCount; start += 64) {
      const end = Math.min(combCount, start + 64);
      zeroGradBuffers(gBuf);
      for (let b = start; b < end; b++) {
        const idx = order[b];
        accumulateBackpropSingle(combX, idx * 4096, combY[idx], 1.0, w, scTrain, gBuf, false);
      }
      opt.apply(w, gBuf, end - start, lr, 1e-4, false);
    }
  }
  return { w, combCount };
}

function trainGrowthPlusN(opts: {
  baseW: DecodedCnnWeights;
  name: string;
  kAdd: number;
  rTrainSamples: TaggedRepairSample[];
  rTrainCache: { H: Float32Array; P?: Float32Array };
  replayCache: { H: Float32Array; P?: Float32Array };
  replayY: Uint8Array;
  replayTotal: number;
  copiesPerSample: number;
  epochs: number;
  lr: number;
  seed: number;
}) {
  const {
    baseW,
    name,
    kAdd,
    rTrainSamples,
    replayCache,
    replayY,
    replayTotal,
    copiesPerSample,
    epochs,
    lr,
    seed,
  } = opts;

  const H_DIM = baseW.hiddenDim; // 96
  const H_NEW = H_DIM + kAdd;
  const POOLED = baseW.pooledDim; // 768
  const w = cloneCnnWeights(baseW, name);
  w.hiddenDim = H_NEW;
  w.fc1W = new Float32Array(H_NEW * POOLED);
  w.fc1W.set(baseW.fc1W, 0);
  w.fc1b = new Float32Array(H_NEW);
  w.fc1b.set(baseW.fc1b, 0);
  w.headW = new Float32Array(11 * H_NEW);
  w.headb = new Float32Array(baseW.headb);
  for (let k = 0; k < 11; k++) {
    w.headW.set(baseW.headW.subarray(k * H_DIM, (k + 1) * H_DIM), k * H_NEW);
  }

  // Extract frozen p3 & h0 for augmented R_train
  const augR = buildAugmentedTrainBatch(rTrainSamples, copiesPerSample, seed);
  const augCache = extractBackboneCache(baseW, augR.X, augR.count, true);
  const combCount = augR.count + replayTotal;

  // Initialize new fc1 rows as contrastive prototypes: R_train class pooled mean minus nominal class pooled mean
  const nomSums = Array.from({ length: 11 }, () => new Float64Array(POOLED));
  const nomCnts = new Int32Array(11);
  for (let n = 0; n < replayTotal; n++) {
    const lbl = replayY[n];
    nomCnts[lbl]++;
    const pOff = n * POOLED;
    for (let i = 0; i < POOLED; i++) nomSums[lbl][i] += replayCache.P![pOff + i];
  }
  const repSums = Array.from({ length: 11 }, () => new Float64Array(POOLED));
  const repCnts = new Int32Array(11);
  for (let n = 0; n < augR.count; n++) {
    const lbl = augR.Y[n];
    repCnts[lbl]++;
    const pOff = n * POOLED;
    for (let i = 0; i < POOLED; i++) repSums[lbl][i] += augCache.P![pOff + i];
  }

  const rng = mulberry32(seed + 91);
  for (let m = 0; m < kAdd; m++) {
    const c = m < 10 ? m : m < 20 ? m - 10 : m < 30 ? m - 20 : 10;
    const row = (H_DIM + m) * POOLED;
    let norm2 = 0;
    let dotNom = 0;
    let dotRep = 0;
    for (let i = 0; i < POOLED; i++) {
      const mr = repCnts[c] > 0 ? repSums[c][i] / repCnts[c] : 0;
      const mn = nomCnts[c] > 0 ? nomSums[c][i] / nomCnts[c] : 0;
      const v = mr - mn + (rng() - 0.5) * 0.04;
      w.fc1W[row + i] = v;
      norm2 += v * v;
    }
    const invN = 1 / Math.max(1e-6, Math.sqrt(norm2));
    for (let i = 0; i < POOLED; i++) {
      w.fc1W[row + i] *= invN;
      if (repCnts[c] > 0) dotRep += (repSums[c][i] / repCnts[c]) * w.fc1W[row + i];
      if (nomCnts[c] > 0) dotNom += (nomSums[c][i] / nomCnts[c]) * w.fc1W[row + i];
    }
    // Bias so prototype fires mostly on postal shift, stays quiet on nominal
    w.fc1b[H_DIM + m] = -0.35 * (dotRep + dotNom);
  }

  const combH0 = new Float32Array(combCount * H_DIM);
  combH0.set(augCache.H, 0);
  combH0.set(replayCache.H, augR.count * H_DIM);
  const combP = new Float32Array(combCount * POOLED);
  combP.set(augCache.P!, 0);
  combP.set(replayCache.P!, augR.count * POOLED);
  const combY = new Uint8Array(combCount);
  combY.set(augR.Y, 0);
  combY.set(replayY, augR.count);

  const mFcNew = new Float32Array(kAdd * POOLED);
  const vFcNew = new Float32Array(kAdd * POOLED);
  const mFcB = new Float32Array(kAdd);
  const vFcB = new Float32Array(kAdd);
  const mHead = new Float32Array(11 * kAdd);
  const vHead = new Float32Array(11 * kAdd);
  const gFcNew = new Float32Array(kAdd * POOLED);
  const gFcB = new Float32Array(kAdd);
  const gHead = new Float32Array(11 * kAdd);

  const order = new Int32Array(combCount);
  for (let i = 0; i < combCount; i++) order[i] = i;
  const hFullTmp = new Float32Array(H_NEW);
  const dhNew = new Float32Array(kAdd);
  const lTmp = new Float64Array(11);
  const pTmp = new Float64Array(11);
  let step = 0;

  for (let ep = 0; ep < epochs; ep++) {
    for (let i = combCount - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = order[i];
      order[i] = order[j];
      order[j] = tmp;
    }
    for (let start = 0; start < combCount; start += 64) {
      const end = Math.min(combCount, start + 64);
      const bLen = end - start;
      gFcNew.fill(0);
      gFcB.fill(0);
      gHead.fill(0);
      for (let b = start; b < end; b++) {
        const idx = order[b];
        hFullTmp.set(combH0.subarray(idx * H_DIM, (idx + 1) * H_DIM), 0);
        const pOff = idx * POOLED;
        for (let m = 0; m < kAdd; m++) {
          let s = w.fc1b[H_DIM + m];
          const row = (H_DIM + m) * POOLED;
          for (let i = 0; i < POOLED; i++) s += combP[pOff + i] * w.fc1W[row + i];
          hFullTmp[H_DIM + m] = s > 0 ? s : 0;
        }
        let maxL = -Infinity;
        for (let k = 0; k < 11; k++) {
          let s = w.headb[k];
          const row = k * H_NEW;
          for (let j = 0; j < H_NEW; j++) s += hFullTmp[j] * w.headW[row + j];
          lTmp[k] = s;
          if (s > maxL) maxL = s;
        }
        let sumE = 0;
        for (let k = 0; k < 11; k++) {
          const e = Math.exp(lTmp[k] - maxL);
          pTmp[k] = e;
          sumE += e;
        }
        dhNew.fill(0);
        const label = combY[idx];
        const isNominal = idx >= augR.count;
        for (let k = 0; k < 11; k++) {
          const dl = pTmp[k] / sumE - (k === label ? 1 : 0);
          const headRow = k * H_NEW;
          const gRow = k * kAdd;
          for (let m = 0; m < kAdd; m++) {
            const hm = hFullTmp[H_DIM + m];
            if (hm > 0) gHead[gRow + m] += dl * hm;
            dhNew[m] += dl * w.headW[headRow + H_DIM + m];
          }
        }
        for (let m = 0; m < kAdd; m++) {
          if (hFullTmp[H_DIM + m] <= 0) continue;
          // L1 sparsity penalty on nominal replay so base neurons stay undisturbed
          const sparsity = isNominal ? 0.002 : 0;
          const d = dhNew[m] + sparsity;
          gFcB[m] += d;
          const gRow = m * POOLED;
          for (let i = 0; i < POOLED; i++) gFcNew[gRow + i] += d * combP[pOff + i];
        }
      }
      step++;
      const bc1 = 1 - Math.pow(0.9, step);
      const bc2 = 1 - Math.pow(0.999, step);
      const invB = 1 / bLen;
      for (let m = 0; m < kAdd; m++) {
        const gb = gFcB[m] * invB;
        mFcB[m] = 0.9 * mFcB[m] + 0.1 * gb;
        vFcB[m] = 0.999 * vFcB[m] + 0.001 * gb * gb;
        w.fc1b[H_DIM + m] -= lr * ((mFcB[m] / bc1) / (Math.sqrt(vFcB[m] / bc2) + 1e-8));
        const baseRow = (H_DIM + m) * POOLED;
        const gRow = m * POOLED;
        for (let i = 0; i < POOLED; i++) {
          const gi = gFcNew[gRow + i] * invB + 1e-4 * w.fc1W[baseRow + i];
          mFcNew[gRow + i] = 0.9 * mFcNew[gRow + i] + 0.1 * gi;
          vFcNew[gRow + i] = 0.999 * vFcNew[gRow + i] + 0.001 * gi * gi;
          w.fc1W[baseRow + i] -= lr * ((mFcNew[gRow + i] / bc1) / (Math.sqrt(vFcNew[gRow + i] / bc2) + 1e-8));
        }
      }
      for (let k = 0; k < 11; k++) {
        const headRow = k * H_NEW;
        const gRow = k * kAdd;
        for (let m = 0; m < kAdd; m++) {
          const idx = headRow + H_DIM + m;
          const gIdx = gRow + m;
          const gi = gHead[gIdx] * invB + 1e-4 * w.headW[idx];
          mHead[gIdx] = 0.9 * mHead[gIdx] + 0.1 * gi;
          vHead[gIdx] = 0.999 * vHead[gIdx] + 0.001 * gi * gi;
          w.headW[idx] -= lr * ((mHead[gIdx] / bc1) / (Math.sqrt(vHead[gIdx] / bc2) + 1e-8));
        }
      }
    }
  }
  return { w, combCount };
}

function buildLlmDiagnosticPayload(opts: {
  headW: Float32Array;
  headb: Float32Array;
  rTrainH: Float32Array;
  rTrainY: Uint8Array;
  rTrainCount: number;
  replayH: Float32Array;
  replayY: Uint8Array;
  replayCount: number;
}) {
  const { headW, headb, rTrainH, rTrainY, rTrainCount, replayH, replayY, replayCount } = opts;
  const D = 96;
  const C = 11;

  // Nominal mean activations per neuron (MNIST digits vs OOD)
  const nomDigitMean = new Float64Array(D);
  const nomOodMean = new Float64Array(D);
  let nomDigCnt = 0;
  let nomOodCnt = 0;
  for (let i = 0; i < replayCount; i++) {
    const off = i * D;
    if (replayY[i] === 10) {
      nomOodCnt++;
      for (let j = 0; j < D; j++) nomOodMean[j] += replayH[off + j];
    } else {
      nomDigCnt++;
      for (let j = 0; j < D; j++) nomDigitMean[j] += replayH[off + j];
    }
  }
  for (let j = 0; j < D; j++) {
    nomDigitMean[j] /= Math.max(1, nomDigCnt);
    nomOodMean[j] /= Math.max(1, nomOodCnt);
  }

  // Evaluate R_train logits/probs & gather per-class residuals
  const rClassCounts = new Int32Array(C);
  const rClassCorrect = new Int32Array(C);
  const rMeanHByClass = Array.from({ length: C }, () => new Float64Array(D));
  const nomMeanHByClass = Array.from({ length: C }, () => new Float64Array(D));
  const nomCntByClass = new Int32Array(C);
  for (let i = 0; i < replayCount; i++) {
    const lbl = replayY[i];
    nomCntByClass[lbl]++;
    const off = i * D;
    for (let j = 0; j < D; j++) nomMeanHByClass[lbl][j] += replayH[off + j];
  }
  for (let k = 0; k < C; k++) {
    for (let j = 0; j < D; j++) nomMeanHByClass[k][j] /= Math.max(1, nomCntByClass[k]);
  }

  // Sensitivity score S[k, j] = mean_{R_train} (1[y=k] - p_k) * h_j
  const sensR = new Float64Array(C * D);
  const confusions: Record<string, number> = {};
  const logits = new Float64Array(C);
  const probs = new Float64Array(C);

  for (let i = 0; i < rTrainCount; i++) {
    const off = i * D;
    const yTrue = rTrainY[i];
    rClassCounts[yTrue]++;
    let maxL = -Infinity;
    let pred = 0;
    for (let k = 0; k < C; k++) {
      let s = headb[k];
      const row = k * D;
      for (let j = 0; j < D; j++) s += rTrainH[off + j] * headW[row + j];
      logits[k] = s;
      if (s > maxL) {
        maxL = s;
        pred = k;
      }
    }
    let sumE = 0;
    for (let k = 0; k < C; k++) {
      const e = Math.exp(logits[k] - maxL);
      probs[k] = e;
      sumE += e;
    }
    if (pred === yTrue) rClassCorrect[yTrue]++;
    else {
      const key = `${yTrue}->${pred}`;
      confusions[key] = (confusions[key] ?? 0) + 1;
    }
    for (let k = 0; k < C; k++) {
      const targetGain = (k === yTrue ? 1 : 0) - probs[k] / sumE;
      for (let j = 0; j < D; j++) {
        const hj = rTrainH[off + j];
        rMeanHByClass[yTrue][j] += hj;
        sensR[k * D + j] += targetGain * hj;
      }
    }
  }
  for (let k = 0; k < C; k++) {
    for (let j = 0; j < D; j++) {
      rMeanHByClass[k][j] /= Math.max(1, rClassCounts[k]);
      sensR[k * D + j] /= Math.max(1, rTrainCount);
    }
  }

  // For each class 0..10, extract top 10 highest-|sensR| neurons with current W, nomMean, rClassMean
  const perClassCandidates = Array.from({ length: C }, (_, k) => {
    const scored = Array.from({ length: D }, (__, j) => ({
      neuronIdx: j,
      currentW: Number(headW[k * D + j].toFixed(4)),
      residualSignal: Number(sensR[k * D + j].toFixed(4)),
      rClassMeanH: Number(rMeanHByClass[k][j].toFixed(3)),
      nomClassMeanH: Number(nomMeanHByClass[k][j].toFixed(3)),
      nomOodMeanH: Number(nomOodMean[j].toFixed(3)),
      nomAllDigitMeanH: Number(nomDigitMean[j].toFixed(3)),
    }))
      .sort((a, b) => Math.abs(b.residualSignal) - Math.abs(a.residualSignal))
      .slice(0, 10);
    return {
      classIdx: k,
      rTrainCorrect: `${rClassCorrect[k]}/${rClassCounts[k]}`,
      topCandidateNeurons: scored,
    };
  });

  return {
    rTrainCorrectTotal: Array.from(rClassCorrect).reduce((a, b) => a + b, 0),
    rTrainCount,
    topConfusions: Object.entries(confusions)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 20),
    perClassCandidates,
  };
}

async function runGeminiDirectWeightRepair(opts: {
  baseW: DecodedCnnWeights;
  rTrainH: Float32Array;
  rTrainY: Uint8Array;
  rTrainCount: number;
  replayH: Float32Array;
  replayY: Uint8Array;
  replayCount: number;
  valCleanH: Float32Array;
  valCleanY: Uint8Array;
  valCleanBaseAcc: number;
}) {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey) {
    throw new Error('GEMINI_API_KEY is missing in environment for Slot 4 (LLM Direct).');
  }
  const ai = new GoogleGenAI({
    apiKey,
    httpOptions: {
      timeout: 60000,
      headers: { 'User-Agent': 'aistudio-build' },
    },
  });

  const callGeminiWithFallback = async (prompt: string, systemInstruction: string) => {
    const modelsToTry = ['gemini-4-hydrogen', 'gemini-3.1-flash-lite'];
    let lastErr: unknown = null;
    for (const model of modelsToTry) {
      for (let attempt = 0; attempt < 2; attempt++) {
        try {
          const t0 = performance.now();
          const config: Record<string, unknown> = {
            abortSignal: AbortSignal.timeout(45000),
            systemInstruction,
            responseMimeType: 'application/json',
            responseSchema: {
              type: Type.OBJECT,
              properties: {
                strategySummary: { type: Type.STRING },
                edits: {
                  type: Type.ARRAY,
                  items: {
                    type: Type.OBJECT,
                    properties: {
                      classIdx: { type: Type.INTEGER },
                      neuronIdx: { type: Type.INTEGER },
                      deltaW: { type: Type.NUMBER },
                    },
                    required: ['classIdx', 'neuronIdx', 'deltaW'],
                  },
                },
              },
              required: ['strategySummary', 'edits'],
            },
          };
          if (model.startsWith('gemini-4-')) {
            config.thinkingConfig = { thinkingLevel: ThinkingLevel.LOW };
          }
          const resp = await ai.models.generateContent({
            model,
            contents: prompt,
            config,
          });
          const latencyMs = Math.round(performance.now() - t0);
          const text = (resp.text ?? '').trim();
          const parsed = JSON.parse(text) as {
            strategySummary: string;
            edits: Array<{ classIdx: number; neuronIdx: number; deltaW: number }>;
          };
          return {
            model,
            latencyMs,
            usage: resp.usageMetadata,
            parsed,
          };
        } catch (err) {
          lastErr = err;
          console.log(
            `  [LLM Direct] model=${model} attempt=${attempt + 1} error: ${
              err instanceof Error ? err.message : String(err)
            }`
          );
          await new Promise((r) => setTimeout(r, 800));
        }
      }
    }
    throw lastErr;
  };

  const sysInstr = [
    'You are performing direct targeted weight editing (0 gradient descent epochs) on the 11x96 output head W_head of a 64x64 digit CNN.',
    'The CNN fails on postal-index digits (boxed dashed grid frames causing false Class 10 "Out of range" triggers, plus angular 0..9 confusions).',
    'You receive neuron diagnostics from R_train (n=83) and nominal MNIST+OOD replay:',
    '- residualSignal > 0 means increasing W_head[classIdx, neuronIdx] fixes R_train errors for classIdx.',
    '- residualSignal < 0 means decreasing W_head[classIdx, neuronIdx] suppresses false logits.',
    '- Compare rClassMeanH vs nomClassMeanH vs nomOodMeanH vs nomAllDigitMeanH so you avoid damaging clean MNIST (nomAllDigitMeanH high) or OOD rejection (nomOodMeanH high).',
    'Return 50..110 targeted synapse edits { classIdx (0..10), neuronIdx (0..95), deltaW (within [-2.5, +2.5]) }.',
    'Write strategySummary concisely in Russian.',
  ].join('\n');

  let currentHeadW = new Float32Array(opts.baseW.headW);
  const headb = new Float32Array(opts.baseW.headb);
  let bestHeadW = new Float32Array(currentHeadW);
  let bestScore = -Infinity;
  let bestRTrainAcc = 0;
  let bestValAcc = opts.valCleanBaseAcc;
  const roundLogs: any[] = [];
  let modelUsed = '';
  let totalLatencyMs = 0;

  for (let round = 1; round <= 2; round++) {
    const diag = buildLlmDiagnosticPayload({
      headW: currentHeadW,
      headb,
      rTrainH: opts.rTrainH,
      rTrainY: opts.rTrainY,
      rTrainCount: opts.rTrainCount,
      replayH: opts.replayH,
      replayY: opts.replayY,
      replayCount: opts.replayCount,
    });
    const rEvBefore = evaluateHead(currentHeadW, headb, 96, 11, opts.rTrainH, opts.rTrainY, opts.rTrainCount);
    const valEvBefore = evaluateHead(currentHeadW, headb, 96, 11, opts.valCleanH, opts.valCleanY, 5000);

    const prompt = [
      `Round ${round}/2 of direct synapse inspection (no SGD).`,
      `Current R_train accuracy: ${(rEvBefore.accuracy * 100).toFixed(1)}% (${rEvBefore.correct}/${rEvBefore.n}).`,
      `Current MNIST val_clean accuracy: ${(valEvBefore.accuracy * 100).toFixed(2)}% (baseline ${(opts.valCleanBaseAcc * 100).toFixed(2)}%, keep >= ${((opts.valCleanBaseAcc - 0.03) * 100).toFixed(2)}%).`,
      `Diagnostics JSON:\n${JSON.stringify(diag)}`,
      `Propose targeted deltaW edits for W_head[classIdx, neuronIdx] in JSON.`,
    ].join('\n\n');

    const res = await callGeminiWithFallback(prompt, sysInstr);
    modelUsed = res.model;
    totalLatencyMs += res.latencyMs;

    const candidateW = new Float32Array(currentHeadW);
    let appliedCount = 0;
    for (const ed of res.parsed.edits ?? []) {
      const k = Math.round(Number(ed.classIdx));
      const j = Math.round(Number(ed.neuronIdx));
      const dw = Number(ed.deltaW);
      if (k >= 0 && k < 11 && j >= 0 && j < 96 && Number.isFinite(dw)) {
        const clamped = Math.max(-2.5, Math.min(2.5, dw));
        candidateW[k * 96 + j] += clamped;
        appliedCount++;
      }
    }

    const rEvAfter = evaluateHead(candidateW, headb, 96, 11, opts.rTrainH, opts.rTrainY, opts.rTrainCount);
    const valEvAfter = evaluateHead(candidateW, headb, 96, 11, opts.valCleanH, opts.valCleanY, 5000);
    const penalty = Math.max(0, opts.valCleanBaseAcc - 0.03 - valEvAfter.accuracy);
    const score = rEvAfter.accuracy - 4.0 * penalty + 0.2 * valEvAfter.accuracy;

    console.log(
      `  [LLM Direct] Round ${round} (${res.model}, ${res.latencyMs}ms, edits=${appliedCount}): ` +
        `R_train=${(rEvAfter.accuracy * 100).toFixed(1)}%, val_clean=${(valEvAfter.accuracy * 100).toFixed(2)}%`
    );

    roundLogs.push({
      round,
      model: res.model,
      latencyMs: res.latencyMs,
      appliedEdits: appliedCount,
      rTrainAcc: rEvAfter.accuracy,
      valCleanAcc: valEvAfter.accuracy,
      strategySummary: res.parsed.strategySummary,
      tokens: res.usage?.totalTokenCount ?? null,
    });

    currentHeadW = candidateW;
    if (score > bestScore) {
      bestScore = score;
      bestHeadW = new Float32Array(candidateW);
      bestRTrainAcc = rEvAfter.accuracy;
      bestValAcc = valEvAfter.accuracy;
    }
  }

  const outW = cloneCnnWeights(opts.baseW, 'exp_llm_direct_r');
  outW.headW = bestHeadW;
  let changedWeights = 0;
  for (let i = 0; i < outW.headW.length; i++) {
    if (Math.abs(outW.headW[i] - opts.baseW.headW[i]) > 1e-6) changedWeights++;
  }
  return {
    w: outW,
    modelUsed,
    totalLatencyMs,
    changedWeights,
    bestRTrainAcc,
    bestValAcc,
    roundLogs,
  };
}

function countAllChangedWeights(baseW: DecodedCnnWeights, w: DecodedCnnWeights): number {
  const eps = 1e-6;
  let cnt = 0;
  const cmp = (a: Float32Array, b: Float32Array) => {
    const minL = Math.min(a.length, b.length);
    for (let i = 0; i < minL; i++) if (Math.abs(b[i] - a[i]) > eps) cnt++;
    if (b.length > a.length) cnt += b.length - a.length;
  };
  cmp(baseW.conv1W, w.conv1W);
  cmp(baseW.conv1b, w.conv1b);
  cmp(baseW.dw2W, w.dw2W);
  cmp(baseW.pw2W, w.pw2W);
  cmp(baseW.b2, w.b2);
  cmp(baseW.dw3W, w.dw3W);
  cmp(baseW.pw3W, w.pw3W);
  cmp(baseW.b3, w.b3);
  cmp(baseW.fc1W, w.fc1W);
  cmp(baseW.fc1b, w.fc1b);
  cmp(baseW.headb, w.headb);
  for (let k = 0; k < w.numClasses; k++) {
    for (let j = 0; j < w.hiddenDim; j++) {
      const wNew = w.headW[k * w.hiddenDim + j];
      const w0 = j < baseW.hiddenDim ? baseW.headW[k * baseW.hiddenDim + j] : 0;
      if (Math.abs(wNew - w0) > eps) cnt++;
    }
  }
  return cnt;
}

async function main() {
  const tStart = performance.now();
  const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
  const rawDir = path.join(root, 'data', 'raw');

  console.log('Loading Base CNN (v3_reference_cnn.json), data/repair_set_R.json, and MNIST...');
  const refPayload = JSON.parse(
    fs.readFileSync(path.join(root, 'public', 'weights', 'v3_reference_cnn.json'), 'utf-8')
  ) as CnnWeightsPayload;
  const baseW = decodeCnnWeightsPayload(refPayload);

  const rawR = JSON.parse(
    fs.readFileSync(path.join(root, 'data', 'repair_set_R.json'), 'utf-8')
  ) as RepairSetFile;
  const { rTrain, rTest } = splitRepairSetR(rawR);
  console.log(`Split Repair Set R (${rawR.samples.length}): R_train=${rTrain.length}, R_test=${rTest.length} (strictly held-out).`);

  const rTrainArr = samplesToArrays(rTrain);
  const rTestArr = samplesToArrays(rTest);
  const rTrainBaseCache = extractBackboneCache(baseW, rTrainArr.X, rTrain.length, true);
  const rTestBaseCache = extractBackboneCache(baseW, rTestArr.X, rTest.length, false);
  const rTestBaseEv = evaluateHead(
    baseW.headW,
    baseW.headb,
    baseW.hiddenDim,
    11,
    rTestBaseCache.H,
    rTestArr.Y,
    rTest.length,
    undefined,
    true
  );
  const rTrainBaseEv = evaluateHead(
    baseW.headW,
    baseW.headb,
    baseW.hiddenDim,
    11,
    rTrainBaseCache.H,
    rTrainArr.Y,
    rTrain.length
  );
  console.log(
    `Base CNN baseline: R_train=${(rTrainBaseEv.accuracy * 100).toFixed(1)}% (${rTrainBaseEv.correct}/${rTrainBaseEv.n}), ` +
      `R_test=${(rTestBaseEv.accuracy * 100).toFixed(1)}% (${rTestBaseEv.correct}/${rTestBaseEv.n})`
  );

  // Load MNIST + Fashion + build val & test sets
  const trainAll28 = readIdxImages(path.join(rawDir, 'train-images-idx3-ubyte.gz'));
  const trainAllY = readIdxLabels(path.join(rawDir, 'train-labels-idx1-ubyte.gz'));
  const testClean28 = readIdxImages(path.join(rawDir, 't10k-images-idx3-ubyte.gz'));
  const testCleanY = readIdxLabels(path.join(rawDir, 't10k-labels-idx1-ubyte.gz'));

  const rngSplit = mulberry32(42);
  const perm = new Int32Array(60000);
  for (let i = 0; i < 60000; i++) perm[i] = i;
  for (let i = 59999; i > 0; i--) {
    const j = Math.floor(rngSplit() * (i + 1));
    const tmp = perm[i];
    perm[i] = perm[j];
    perm[j] = tmp;
  }
  const train55k = perm.slice(0, 55000);
  const val5k = perm.slice(55000, 60000);

  const valCleanX = new Float32Array(5000 * 4096);
  const valCleanY = new Uint8Array(5000);
  for (let i = 0; i < 5000; i++) {
    upsample28To64(trainAll28, val5k[i] * 784, valCleanX, i * 4096);
    valCleanY[i] = trainAllY[val5k[i]];
  }
  const valCleanBaseH = extractBackboneCache(baseW, valCleanX, 5000).H;
  const valCleanBaseAcc = evaluateHead(baseW.headW, baseW.headb, baseW.hiddenDim, 11, valCleanBaseH, valCleanY, 5000).accuracy;

  const testCleanX = new Float32Array(10000 * 4096);
  for (let i = 0; i < 10000; i++) upsample28To64(testClean28, i * 784, testCleanX, i * 4096);
  const testCleanBaseH = extractBackboneCache(baseW, testCleanX, 10000).H;
  const testCleanBaseEv = evaluateHead(
    baseW.headW,
    baseW.headb,
    baseW.hiddenDim,
    11,
    testCleanBaseH,
    testCleanY,
    10000,
    undefined,
    true
  );

  // Build distorted 10k test sets + blind scribble 1k (exact same seeds as Stand 3.1)
  const buildDistortedSet = (srcX: Float32Array, count: number, family: 'narrow' | 'squashed' | 'rot45' | 'thick') => {
    const out = new Float32Array(count * 4096);
    for (let i = 0; i < count; i++) applyDistortion64(srcX, i * 4096, family, out, i * 4096);
    return out;
  };
  const narrowTestX = buildDistortedSet(testCleanX, 10000, 'narrow');
  const squashedTestX = buildDistortedSet(testCleanX, 10000, 'squashed');
  const rot45TestX = buildDistortedSet(testCleanX, 10000, 'rot45');
  const thickTestX = buildDistortedSet(testCleanX, 10000, 'thick');

  const rngOodTest = mulberry32(99911);
  const oodNoiseX = new Float32Array(1000 * 4096);
  const oodScribbleX = new Float32Array(1000 * 4096);
  const oodBlindScribbleX = new Float32Array(1000 * 4096);
  for (let i = 0; i < 1000; i++) {
    generateOodSample64('noise', rngOodTest, oodNoiseX, i * 4096);
    generateOodSample64('scribble', rngOodTest, oodScribbleX, i * 4096);
    generateOodSample64('blind_scribble', rngOodTest, oodBlindScribbleX, i * 4096);
  }

  // Build nominal multi-domain replay (1500 MNIST + 350 OOD)
  const rngReplay = mulberry32(0);
  const rOrder = new Int32Array(55000);
  for (let i = 0; i < 55000; i++) rOrder[i] = i;
  for (let i = 54999; i > 0; i--) {
    const j = Math.floor(rngReplay() * (i + 1));
    const tmp = rOrder[i];
    rOrder[i] = rOrder[j];
    rOrder[j] = tmp;
  }
  const REPLAY_DIGITS = 1500;
  const REPLAY_OOD = 350;
  const replayTotal = REPLAY_DIGITS + REPLAY_OOD;
  const replayX = new Float32Array(replayTotal * 4096);
  const replayY = new Uint8Array(replayTotal);
  const scratchA = new Float32Array(4096);
  const scratchB = new Float32Array(4096);
  for (let i = 0; i < REPLAY_DIGITS; i++) {
    const idx = train55k[rOrder[i]];
    if (i < 600) {
      upsample28To64(trainAll28, idx * 784, replayX, i * 4096);
    } else {
      generateAugmentedDigit64(trainAll28, idx, trainAllY[idx], rngReplay, replayX, i * 4096, scratchA, scratchB);
    }
    replayY[i] = trainAllY[idx];
  }
  const rngReplayOod = mulberry32(8881);
  for (let i = 0; i < REPLAY_OOD; i++) {
    generateOodSample64(i < 280 ? 'scribble' : 'noise', rngReplayOod, replayX, (REPLAY_DIGITS + i) * 4096);
    replayY[REPLAY_DIGITS + i] = CNN_OOD_CLASS;
  }
  const replayCache = extractBackboneCache(baseW, replayX, replayTotal, true);

  // 2-fold internal CV partitions inside R_train ONLY (zero leakage of R_test!)
  const cvFoldA = rTrain.filter((s) => s.variant === 1 || s.slotId === 'b1-ood-1' || s.block === 'manual');
  const cvFoldB = rTrain.filter((s) => s.variant === 2 || s.slotId === 'b2-ood-1');
  const cvArrA = samplesToArrays(cvFoldA);
  const cvArrB = samplesToArrays(cvFoldB);
  const cvCacheA = extractBackboneCache(baseW, cvArrA.X, cvFoldA.length, true);
  const cvCacheB = extractBackboneCache(baseW, cvArrB.X, cvFoldB.length, true);

  // =========================================================================
  // SLOT 3: CWSR (Closed-form 0-epoch null-space repair) — CV on R_train only
  // =========================================================================
  console.log('\n[Slot 3] Tuning CWSR via internal 2-fold CV inside R_train + val5k...');
  let bestCwsrCfg = { ratio: 0.85, gamma: 50, boost: 4.0, score: -Infinity, cvAcc: 0, valAcc: 0 };
  for (const ratio of [0.70, 0.80, 0.85, 0.90, 0.95]) {
    for (const gamma of [5, 15, 50, 150, 400]) {
      for (const boost of [2.0, 4.0, 6.0]) {
        const pA = applyCwsrCnnPatch({
          headW0: baseW.headW, headb0: baseW.headb, hiddenDim: 96, numClasses: 11,
          H_nom: replayCache.H, nNom: replayTotal,
          H_rep: cvCacheA.H, y_rep: cvArrA.Y, nRep: cvFoldA.length,
          nullKeepVarianceRatio: ratio, gamma, targetBoost: boost,
        });
        const evB = evaluateHead(pA.headW_new, pA.headb_new, 96, 11, cvCacheB.H, cvArrB.Y, cvFoldB.length);
        const pB = applyCwsrCnnPatch({
          headW0: baseW.headW, headb0: baseW.headb, hiddenDim: 96, numClasses: 11,
          H_nom: replayCache.H, nNom: replayTotal,
          H_rep: cvCacheB.H, y_rep: cvArrB.Y, nRep: cvFoldB.length,
          nullKeepVarianceRatio: ratio, gamma, targetBoost: boost,
        });
        const evA = evaluateHead(pB.headW_new, pB.headb_new, 96, 11, cvCacheA.H, cvArrA.Y, cvFoldA.length);
        const valA = evaluateHead(pA.headW_new, pA.headb_new, 96, 11, valCleanBaseH, valCleanY, 5000);
        const valB = evaluateHead(pB.headW_new, pB.headb_new, 96, 11, valCleanBaseH, valCleanY, 5000);
        const cvAcc = (evA.correct + evB.correct) / (evA.n + evB.n);
        const valAcc = 0.5 * (valA.accuracy + valB.accuracy);
        const minClean = valCleanBaseAcc - 0.02;
        const score = valAcc >= minClean ? cvAcc + 0.5 * valAcc : cvAcc - 4.0 * (minClean - valAcc);
        if (score > bestCwsrCfg.score) bestCwsrCfg = { ratio, gamma, boost, score, cvAcc, valAcc };
      }
    }
  }
  console.log(`  CWSR CV best: ${JSON.stringify(bestCwsrCfg)}`);
  const cwsrFinal = applyCwsrCnnPatch({
    headW0: baseW.headW, headb0: baseW.headb, hiddenDim: 96, numClasses: 11,
    H_nom: replayCache.H, nNom: replayTotal,
    H_rep: rTrainBaseCache.H, y_rep: rTrainArr.Y, nRep: rTrain.length,
    nullKeepVarianceRatio: bestCwsrCfg.ratio,
    gamma: bestCwsrCfg.gamma,
    targetBoost: bestCwsrCfg.boost,
  });
  const cwsrW = cloneCnnWeights(baseW, 'exp_cwsr');
  cwsrW.headW = cwsrFinal.headW_new;
  cwsrW.headb = cwsrFinal.headb_new;

  // =========================================================================
  // SLOT 2: SGD / Adam Full-Network Fine-Tune — CV on R_train only
  // =========================================================================
  console.log('\n[Slot 2] Tuning SGD/Adam full-CNN via internal 2-fold CV inside R_train...');
  let bestSgdCfg = { lr: 0.0007, epochs: 8, score: -Infinity, cvAcc: 0, valAcc: 0 };
  for (const lr of [0.0004, 0.0007, 0.001]) {
    for (const epochs of [5, 10]) {
      const mA = trainSgdFullCnn({
        baseW, name: 'cv_sgd_a', rTrainSamples: cvFoldA,
        replayX, replayY, replayTotal, copiesPerSample: 14, epochs, lr, seed: 301,
      });
      const hB = extractBackboneCache(mA.w, cvArrB.X, cvFoldB.length).H;
      const evB = evaluateHead(mA.w.headW, mA.w.headb, 96, 11, hB, cvArrB.Y, cvFoldB.length);
      const valH = extractBackboneCache(mA.w, valCleanX, 5000).H;
      const valEv = evaluateHead(mA.w.headW, mA.w.headb, 96, 11, valH, valCleanY, 5000);
      const mB = trainSgdFullCnn({
        baseW, name: 'cv_sgd_b', rTrainSamples: cvFoldB,
        replayX, replayY, replayTotal, copiesPerSample: 14, epochs, lr, seed: 302,
      });
      const hA = extractBackboneCache(mB.w, cvArrA.X, cvFoldA.length).H;
      const evA = evaluateHead(mB.w.headW, mB.w.headb, 96, 11, hA, cvArrA.Y, cvFoldA.length);
      const cvAcc = (evA.correct + evB.correct) / (evA.n + evB.n);
      const valAcc = valEv.accuracy;
      const minClean = valCleanBaseAcc - 0.025;
      const score = valAcc >= minClean ? cvAcc + 0.4 * valAcc : cvAcc - 4.0 * (minClean - valAcc);
      console.log(`  SGD CV lr=${lr} ep=${epochs}: cvR=${(cvAcc * 100).toFixed(1)}% valClean=${(valAcc * 100).toFixed(2)}%`);
      if (score > bestSgdCfg.score) bestSgdCfg = { lr, epochs, score, cvAcc, valAcc };
    }
  }
  console.log(`  SGD CV best: ${JSON.stringify(bestSgdCfg)}`);
  const tSgd0 = performance.now();
  const sgdFinal = trainSgdFullCnn({
    baseW,
    name: 'exp_sgd',
    rTrainSamples: rTrain,
    replayX,
    replayY,
    replayTotal,
    copiesPerSample: 12,
    epochs: bestSgdCfg.epochs,
    lr: bestSgdCfg.lr,
    seed: 333,
  });
  const sgdTimeSec = (performance.now() - tSgd0) / 1000;
  const sgdW = sgdFinal.w;

  // =========================================================================
  // SLOT 4: Gemini Direct Weight Editing (0 SGD epochs!)
  // =========================================================================
  console.log('\n[Slot 4] Running Gemini Direct Weight Inspection & Synapse Editing (0 SGD)...');
  const llmRes = await runGeminiDirectWeightRepair({
    baseW,
    rTrainH: rTrainBaseCache.H,
    rTrainY: rTrainArr.Y,
    rTrainCount: rTrain.length,
    replayH: replayCache.H,
    replayY: replayY,
    replayCount: replayTotal,
    valCleanH: valCleanBaseH,
    valCleanY: valCleanY,
    valCleanBaseAcc,
  });
  const llmW = llmRes.w;

  // =========================================================================
  // SLOT 5: +N Structural Growth (96 -> 96 + K_ADD) atop frozen Base CNN
  // =========================================================================
  console.log('\n[Slot 5] Tuning +N Structural Growth via internal 2-fold CV inside R_train...');
  let bestGrowthCfg = { kAdd: 32, lr: 0.008, epochs: 40, score: -Infinity, cvAcc: 0, valAcc: 0 };
  for (const kAdd of [16, 32]) {
    for (const lr of [0.005, 0.01]) {
      for (const epochs of [35]) {
        const gA = trainGrowthPlusN({
          baseW, name: 'cv_g_a', kAdd, rTrainSamples: cvFoldA, rTrainCache: cvCacheA,
          replayCache, replayY, replayTotal, copiesPerSample: 14, epochs, lr, seed: 501,
        });
        const hB = extractBackboneCache(gA.w, cvArrB.X, cvFoldB.length).H;
        const evB = evaluateHead(gA.w.headW, gA.w.headb, gA.w.hiddenDim, 11, hB, cvArrB.Y, cvFoldB.length);
        const valH = extractBackboneCache(gA.w, valCleanX, 5000).H;
        const valEv = evaluateHead(gA.w.headW, gA.w.headb, gA.w.hiddenDim, 11, valH, valCleanY, 5000);

        const gB = trainGrowthPlusN({
          baseW, name: 'cv_g_b', kAdd, rTrainSamples: cvFoldB, rTrainCache: cvCacheB,
          replayCache, replayY, replayTotal, copiesPerSample: 14, epochs, lr, seed: 502,
        });
        const hA = extractBackboneCache(gB.w, cvArrA.X, cvFoldA.length).H;
        const evA = evaluateHead(gB.w.headW, gB.w.headb, gB.w.hiddenDim, 11, hA, cvArrA.Y, cvFoldA.length);
        const cvAcc = (evA.correct + evB.correct) / (evA.n + evB.n);
        const valAcc = valEv.accuracy;
        const minClean = valCleanBaseAcc - 0.015;
        const score = valAcc >= minClean ? cvAcc + 0.5 * valAcc : cvAcc - 4.0 * (minClean - valAcc);
        console.log(`  Growth +${kAdd} lr=${lr}: cvR=${(cvAcc * 100).toFixed(1)}% valClean=${(valAcc * 100).toFixed(2)}%`);
        if (score > bestGrowthCfg.score) bestGrowthCfg = { kAdd, lr, epochs, score, cvAcc, valAcc };
      }
    }
  }
  console.log(`  Growth CV best: ${JSON.stringify(bestGrowthCfg)}`);
  const tGr0 = performance.now();
  const growthFinal = trainGrowthPlusN({
    baseW,
    name: 'exp_growth',
    kAdd: bestGrowthCfg.kAdd,
    rTrainSamples: rTrain,
    rTrainCache: rTrainBaseCache,
    replayCache,
    replayY,
    replayTotal,
    copiesPerSample: 12,
    epochs: bestGrowthCfg.epochs,
    lr: bestGrowthCfg.lr,
    seed: 616,
  });
  const growthTimeSec = (performance.now() - tGr0) / 1000;
  const growthW = growthFinal.w;

  // =========================================================================
  // FINAL EVALUATION ON STRICTLY HELD-OUT R_test, R_train, MNIST, MULTI-DOMAIN & BLIND OOD
  // =========================================================================
  console.log('\n[Eval] Evaluating all 5 models identically across R_test (n=47), R_train (n=83), MNIST 10k, Multi-domain & Blind OOD...');
  const weightsDir = path.join(root, 'public', 'weights');
  fs.writeFileSync(path.join(weightsDir, 'v3_r_sgd.json'), JSON.stringify(encodeCnnWeightsPayload(sgdW)));
  fs.writeFileSync(path.join(weightsDir, 'v3_r_cwsr.json'), JSON.stringify(encodeCnnWeightsPayload(cwsrW)));
  fs.writeFileSync(path.join(weightsDir, 'v3_r_llm_direct.json'), JSON.stringify(encodeCnnWeightsPayload(llmW)));
  fs.writeFileSync(path.join(weightsDir, 'v3_r_growth.json'), JSON.stringify(encodeCnnWeightsPayload(growthW)));

  const models = [
    { id: 'baseline', slot: 1, w: baseW, timeSec: 745.13, file: 'v3_reference_cnn.json' },
    { id: 'exp_llm_direct', slot: 2, w: llmW, timeSec: llmRes.totalLatencyMs / 1000, file: 'v3_r_llm_direct.json' },
    { id: 'exp_cwsr', slot: 3, w: cwsrW, timeSec: cwsrFinal.timeMs / 1000, file: 'v3_r_cwsr.json' },
    { id: 'exp_growth', slot: 5, w: growthW, timeSec: growthTimeSec, file: 'v3_r_growth.json' },
    { id: 'exp_sgd', slot: 6, w: sgdW, timeSec: sgdTimeSec, file: 'v3_r_sgd.json' },
  ];

  const evalSummary: Record<string, any> = {};

  for (const m of models) {
    const rTestH = extractBackboneCache(m.w, rTestArr.X, rTest.length).H;
    const rTrainH = extractBackboneCache(m.w, rTrainArr.X, rTrain.length).H;
    const rTestEv = evaluateHead(
      m.w.headW, m.w.headb, m.w.hiddenDim, 11, rTestH, rTestArr.Y, rTest.length,
      m.id === 'baseline' ? undefined : rTestBaseEv.mask, false
    );
    const rTrainEv = evaluateHead(
      m.w.headW, m.w.headb, m.w.hiddenDim, 11, rTrainH, rTrainArr.Y, rTrain.length
    );
    const cleanH = m.id === 'baseline' ? testCleanBaseH : extractBackboneCache(m.w, testCleanX, 10000).H;
    const cleanEv = evaluateHead(
      m.w.headW, m.w.headb, m.w.hiddenDim, 11, cleanH, testCleanY, 10000,
      m.id === 'baseline' ? undefined : testCleanBaseEv.mask, false
    );
    const narrowEv = evaluateHead(
      m.w.headW, m.w.headb, m.w.hiddenDim, 11, extractBackboneCache(m.w, narrowTestX, 10000).H, testCleanY, 10000
    );
    const squashedEv = evaluateHead(
      m.w.headW, m.w.headb, m.w.hiddenDim, 11, extractBackboneCache(m.w, squashedTestX, 10000).H, testCleanY, 10000
    );
    const rot45Ev = evaluateHead(
      m.w.headW, m.w.headb, m.w.hiddenDim, 11, extractBackboneCache(m.w, rot45TestX, 10000).H, testCleanY, 10000
    );
    const thickEv = evaluateHead(
      m.w.headW, m.w.headb, m.w.hiddenDim, 11, extractBackboneCache(m.w, thickTestX, 10000).H, testCleanY, 10000
    );
    const blindOod = scoreTop1Ood(m.w, oodBlindScribbleX, 1000);
    const noiseOod = scoreTop1Ood(m.w, oodNoiseX, 1000);
    const perBlock = evaluatePerBlock(rTest, rTestEv.preds);
    const changedWeights = m.id === 'baseline' ? 0 : countAllChangedWeights(baseW, m.w);

    const { mask: _m1, preds: _p1, ...rTestStripped } = rTestEv;
    const { mask: _m2, preds: _p2, ...cleanStripped } = cleanEv;

    evalSummary[m.id] = {
      id: m.id,
      slotOrder: m.slot,
      weightsFile: `/weights/${m.file}`,
      hiddenDim: m.w.hiddenDim,
      changedWeights,
      timeSec: Number(m.timeSec.toFixed(3)),
      rTrain: {
        n: rTrainEv.n,
        correct: rTrainEv.correct,
        accuracy: rTrainEv.accuracy,
      },
      rTest: {
        ...rTestStripped,
        perBlock,
      },
      mnistTest: cleanStripped,
      domainMetrics: {
        clean: cleanEv.accuracy,
        narrow: narrowEv.accuracy,
        squashed: squashedEv.accuracy,
        rot45: rot45Ev.accuracy,
        thick: thickEv.accuracy,
        blindOod,
        noiseOod,
      },
    };

    console.log(
      `  [${m.slot}. ${m.id.padEnd(15)}] h=${m.w.hiddenDim} dW=${String(changedWeights).padStart(5)} | ` +
        `R_train=${(rTrainEv.accuracy * 100).toFixed(1)}% | ` +
        `R_test=${(rTestEv.accuracy * 100).toFixed(1)}% (${rTestEv.correct}/${rTestEv.n}, +${rTestEv.flipsFixed ?? 0}/-${rTestEv.flipsBroken ?? 0}, p=${rTestEv.mcnemarP !== undefined ? rTestEv.mcnemarP.toExponential(2) : '—'}) | ` +
        `b1=${(perBlock.b1.accuracy * 100).toFixed(0)}% b2=${(perBlock.b2.accuracy * 100).toFixed(0)}% b3=${(perBlock.b3.accuracy * 100).toFixed(0)}% b4=${(perBlock.b4.accuracy * 100).toFixed(0)}% | ` +
        `MNIST=${(cleanEv.accuracy * 100).toFixed(2)}% narrow=${(narrowEv.accuracy * 100).toFixed(1)}% rot45=${(rot45Ev.accuracy * 100).toFixed(1)}% blindOOD=${(blindOod * 100).toFixed(1)}%`
    );
  }

  const outJson = {
    generatedAt: new Date().toISOString(),
    split: {
      totalSamples: rawR.samples.length,
      rTrainCount: rTrain.length,
      rTestCount: rTest.length,
      rTrainBreakdown: {
        b1: rTrain.filter((s) => s.block === 'b1').length,
        b2: rTrain.filter((s) => s.block === 'b2').length,
        b3: rTrain.filter((s) => s.block === 'b3').length,
        b4: rTrain.filter((s) => s.block === 'b4').length,
        manual: rTrain.filter((s) => s.block === 'manual').length,
      },
      rTestBreakdown: {
        b1: rTest.filter((s) => s.block === 'b1').length,
        b2: rTest.filter((s) => s.block === 'b2').length,
        b3: rTest.filter((s) => s.block === 'b3').length,
        b4: rTest.filter((s) => s.block === 'b4').length,
        manual: rTest.filter((s) => s.block === 'manual').length,
      },
    },
    tuning: {
      sgd: bestSgdCfg,
      cwsr: bestCwsrCfg,
      llmDirect: {
        modelUsed: llmRes.modelUsed,
        totalLatencyMs: llmRes.totalLatencyMs,
        changedWeights: llmRes.changedWeights,
        rounds: llmRes.roundLogs,
      },
      growth: bestGrowthCfg,
    },
    models: evalSummary,
    wallTimeSeconds: Number(((performance.now() - tStart) / 1000).toFixed(2)),
  };

  fs.writeFileSync(path.join(root, 'experiment_v3', 'repair_r_results.json'), JSON.stringify(outJson, null, 2));
  console.log(`\nSaved experiment_v3/repair_r_results.json in ${outJson.wallTimeSeconds}s.`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
