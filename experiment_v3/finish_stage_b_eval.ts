import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import crypto from 'node:crypto';
import {
  cloneCnnWeights,
  CNN_OOD_CLASS,
  createForwardScratch,
  CnnWeightsPayload,
  DecodedCnnWeights,
  decodeCnnWeightsPayload,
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
  savePooled = false
): { H: Float32Array; P?: Float32Array } {
  const sc = createForwardScratch(w.c1Channels, w.c2Channels, w.c3Channels);
  const H = new Float32Array(count * w.hiddenDim);
  const P = savePooled ? new Float32Array(count * w.pooledDim) : undefined;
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

function scoreTop1OodFromH(
  headW: Float32Array,
  headb: Float32Array,
  hiddenDim: number,
  numClasses: number,
  H: Float32Array,
  count: number
): number {
  let oodHits = 0;
  for (let i = 0; i < count; i++) {
    const off = i * hiddenDim;
    let maxL = -Infinity;
    let pred = 0;
    for (let k = 0; k < numClasses; k++) {
      let s = headb[k];
      const row = k * hiddenDim;
      for (let j = 0; j < hiddenDim; j++) s += H[off + j] * headW[row + j];
      if (s > maxL) {
        maxL = s;
        pred = k;
      }
    }
    if (pred === CNN_OOD_CLASS) oodHits++;
  }
  return oodHits / count;
}

function splitRepairSetR(raw: RepairSetFile): {
  rTrain: TaggedRepairSample[];
  rTest: TaggedRepairSample[];
} {
  const chron = [...raw.samples].sort((a, b) => a.createdAt.localeCompare(b.createdAt));
  let blkIdx = 1;
  let seen = new Set<number>();
  const cnt: Record<string, number> = {};
  const rTrain: TaggedRepairSample[] = [];
  const rTest: TaggedRepairSample[] = [];

  for (let i = 0; i < chron.length; i++) {
    const s = chron[i];
    const prev = i > 0 ? chron[i - 1] : null;
    if (
      prev &&
      prev.trueLabel === 9 &&
      seen.size >= 9 &&
      (s.trueLabel === CNN_OOD_CLASS || s.trueLabel === 0)
    ) {
      blkIdx++;
      seen = new Set<number>();
    }
    const block: TaggedRepairSample['block'] =
      blkIdx === 1 ? 'b1' : blkIdx === 2 ? 'b2' : blkIdx === 3 ? 'b3' : blkIdx === 4 ? 'b4' : 'manual';
    if (s.trueLabel <= 9) seen.add(s.trueLabel);
    const key = `${block}-${s.trueLabel}`;
    cnt[key] = (cnt[key] ?? 0) + 1;
    const occ = cnt[key];
    const slotId = `${block}-${s.trueLabel === 10 ? 'ood' : s.trueLabel}-${occ}`;

    const tagged: TaggedRepairSample = {
      id: s.id,
      slotId,
      block,
      variant: occ,
      trueLabel: s.trueLabel,
      x64: Float32Array.from(s.input64x64),
    };

    if (
      block !== 'manual' &&
      ((s.trueLabel === CNN_OOD_CLASS && blkIdx <= 2 && occ === 1) ||
        (s.trueLabel !== CNN_OOD_CLASS && occ <= 2))
    ) {
      rTrain.push(tagged);
    } else {
      rTest.push(tagged);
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

function jitterSample64(src: Float32Array, rng: () => number): Float32Array {
  const out = new Float32Array(4096);
  const dx = (rng() - 0.5) * 4.0;
  const dy = (rng() - 0.5) * 4.0;
  const ang = ((rng() - 0.5) * 8 * Math.PI) / 180;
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

function trainGrowthPlusN(opts: {
  baseW: DecodedCnnWeights;
  name: string;
  kAdd: number;
  rTrainSamples: TaggedRepairSample[];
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

  const H_DIM = baseW.hiddenDim;
  const H_NEW = H_DIM + kAdd;
  const POOLED = baseW.pooledDim;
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

  const augR = buildAugmentedTrainBatch(rTrainSamples, copiesPerSample, seed);
  const augCache = extractBackboneCache(baseW, augR.X, augR.count, true);
  const combCount = augR.count + replayTotal;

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

async function main() {
  const tStart = performance.now();
  const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
  const rawDir = path.join(root, 'data', 'raw');
  const weightsDir = path.join(root, 'public', 'weights');

  const basePayload = JSON.parse(fs.readFileSync(path.join(weightsDir, 'v3_reference_cnn.json'), 'utf-8')) as CnnWeightsPayload;
  const baseW = decodeCnnWeightsPayload(basePayload);

  const growthPath = path.join(weightsDir, 'v3_r_growth.json');
  const growthBytes = fs.readFileSync(growthPath);
  const growthW = decodeCnnWeightsPayload(JSON.parse(growthBytes.toString('utf-8')) as CnnWeightsPayload);
  const growthSha256 = crypto.createHash('sha256').update(growthBytes).digest('hex');
  const growthWrittenAt = fs.statSync(growthPath).mtime.toISOString();

  const sgdPath = path.join(weightsDir, 'v3_r_sgd.json');
  const sgdBytes = fs.readFileSync(sgdPath);
  const sgdW = decodeCnnWeightsPayload(JSON.parse(sgdBytes.toString('utf-8')) as CnnWeightsPayload);
  const sgdSha256 = crypto.createHash('sha256').update(sgdBytes).digest('hex');
  const sgdWrittenAt = fs.statSync(sgdPath).mtime.toISOString();

  const repairPathPrimary = path.join(root, 'data', 'repair_set_R.json');
  const repairPathFallback = path.join(root, 'public', 'assets', 'aistudio', 'atdigit_R_130samples_2026-11-22_5fe2ba22.json');
  const repairPath = fs.existsSync(repairPathPrimary) ? repairPathPrimary : repairPathFallback;
  const rawR = JSON.parse(fs.readFileSync(repairPath, 'utf-8')) as RepairSetFile;
  const { rTrain, rTest } = splitRepairSetR(rawR);

  const rTrainArr = samplesToArrays(rTrain);
  const rTestArr = samplesToArrays(rTest);
  const rTestBaseH = extractBackboneCache(baseW, rTestArr.X, rTest.length).H;
  const rTestBaseEv = evaluateHead(baseW.headW, baseW.headb, 96, 11, rTestBaseH, rTestArr.Y, rTest.length, undefined, true);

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
  const valCleanBaseCache = extractBackboneCache(baseW, valCleanX, 5000, true);
  const valCleanBaseH = valCleanBaseCache.H;
  const valCleanBaseP = valCleanBaseCache.P!;
  const valCleanBaseAcc = evaluateHead(baseW.headW, baseW.headb, 96, 11, valCleanBaseH, valCleanY, 5000).accuracy;

  function evalGrowthFromCached(w: DecodedCnnWeights, baseH: Float32Array, baseP: Float32Array, y: Uint8Array, count: number) {
    const H_BASE = baseW.hiddenDim;
    const H_NEW = w.hiddenDim;
    const kAdd = H_NEW - H_BASE;
    const POOLED = w.pooledDim;
    const H_full = new Float32Array(count * H_NEW);
    for (let i = 0; i < count; i++) {
      H_full.set(baseH.subarray(i * H_BASE, (i + 1) * H_BASE), i * H_NEW);
      const pOff = i * POOLED;
      const hOff = i * H_NEW + H_BASE;
      for (let m = 0; m < kAdd; m++) {
        let s = w.fc1b[H_BASE + m];
        const row = (H_BASE + m) * POOLED;
        for (let p = 0; p < POOLED; p++) s += baseP[pOff + p] * w.fc1W[row + p];
        H_full[hOff + m] = s > 0 ? s : 0;
      }
    }
    return evaluateHead(w.headW, w.headb, H_NEW, 11, H_full, y, count);
  }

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

  const cvFoldA = rTrain.filter((s) => (s.variant === 1 && s.slotId !== 'b2-ood-1') || s.slotId === 'b1-ood-1' || s.block === 'manual');
  const cvFoldB = rTrain.filter((s) => s.variant === 2 || s.slotId === 'b2-ood-1');
  const cvArrA = samplesToArrays(cvFoldA);
  const cvArrB = samplesToArrays(cvFoldB);
  const cvCacheA = extractBackboneCache(baseW, cvArrA.X, cvFoldA.length, true);
  const cvCacheB = extractBackboneCache(baseW, cvArrB.X, cvFoldB.length, true);

  const phaseArg = process.argv.find((a) => a.startsWith('--phase='))?.split('=')[1] ?? 'all';
  const resultsPath = path.join(root, 'experiment_v3', 'repair_r_results.json');

  if (phaseArg === 'all' || phaseArg === 'eval') {
    // 1. Evaluate saved Slot 6 & Slot 7 across all held-out test sets FIRST
    console.log('[1/3] Evaluating saved v3_r_growth.json & v3_r_sgd.json on all held-out benchmarks...');
    const testCleanX = new Float32Array(10000 * 4096);
    for (let i = 0; i < 10000; i++) upsample28To64(testClean28, i * 784, testCleanX, i * 4096);
    const buildDistortedSet = (srcX: Float32Array, count: number, family: 'narrow' | 'squashed' | 'rot45' | 'thick') => {
      const out = new Float32Array(count * 4096);
      for (let i = 0; i < count; i++) applyDistortion64(srcX, i * 4096, family, out, i * 4096);
      return out;
    };
    const narrowX = buildDistortedSet(testCleanX, 10000, 'narrow');
    const squashedX = buildDistortedSet(testCleanX, 10000, 'squashed');
    const rot45X = buildDistortedSet(testCleanX, 10000, 'rot45');
    const thickX = buildDistortedSet(testCleanX, 10000, 'thick');

    const rngOodTest = mulberry32(99911);
    const oodNoiseX = new Float32Array(1000 * 4096);
    const oodScribbleX = new Float32Array(1000 * 4096);
    const oodBlindScribbleX = new Float32Array(1000 * 4096);
    for (let i = 0; i < 1000; i++) {
      generateOodSample64('noise', rngOodTest, oodNoiseX, i * 4096);
      generateOodSample64('scribble', rngOodTest, oodScribbleX, i * 4096);
      generateOodSample64('blind_scribble', rngOodTest, oodBlindScribbleX, i * 4096);
    }
    const testCleanBaseH = extractBackboneCache(baseW, testCleanX, 10000).H;
    const testCleanBaseEv = evaluateHead(baseW.headW, baseW.headb, 96, 11, testCleanBaseH, testCleanY, 10000, undefined, true);

    function evaluateModelEntry(opts: {
      id: string;
      slotOrder: number;
      weightsFile: string;
      weightsSha256: string;
      writtenAt: string;
      w: DecodedCnnWeights;
      timeSec: number;
    }) {
      const { id, slotOrder, weightsFile, weightsSha256, writtenAt, w, timeSec } = opts;
      const rTrainH = extractBackboneCache(w, rTrainArr.X, rTrain.length).H;
      const rTestH = extractBackboneCache(w, rTestArr.X, rTest.length).H;
      const cleanH = extractBackboneCache(w, testCleanX, 10000).H;
      const narrowH = extractBackboneCache(w, narrowX, 10000).H;
      const squashedH = extractBackboneCache(w, squashedX, 10000).H;
      const rot45H = extractBackboneCache(w, rot45X, 10000).H;
      const thickH = extractBackboneCache(w, thickX, 10000).H;
      const oodBlindH = extractBackboneCache(w, oodBlindScribbleX, 1000).H;
      const oodNoiseH = extractBackboneCache(w, oodNoiseX, 1000).H;

      const rTrainEv = evaluateHead(w.headW, w.headb, w.hiddenDim, 11, rTrainH, rTrainArr.Y, rTrain.length);
      const rTestEv = evaluateHead(w.headW, w.headb, w.hiddenDim, 11, rTestH, rTestArr.Y, rTest.length, rTestBaseEv.mask, false);
      const cleanEv = evaluateHead(w.headW, w.headb, w.hiddenDim, 11, cleanH, testCleanY, 10000, testCleanBaseEv.mask, false);
      const narrowEv = evaluateHead(w.headW, w.headb, w.hiddenDim, 11, narrowH, testCleanY, 10000);
      const squashedEv = evaluateHead(w.headW, w.headb, w.hiddenDim, 11, squashedH, testCleanY, 10000);
      const rot45Ev = evaluateHead(w.headW, w.headb, w.hiddenDim, 11, rot45H, testCleanY, 10000);
      const thickEv = evaluateHead(w.headW, w.headb, w.hiddenDim, 11, thickH, testCleanY, 10000);
      const blindOod = scoreTop1OodFromH(w.headW, w.headb, w.hiddenDim, 11, oodBlindH, 1000);
      const noiseOod = scoreTop1OodFromH(w.headW, w.headb, w.hiddenDim, 11, oodNoiseH, 1000);
      const perBlock = evaluatePerBlock(rTest, rTestEv.preds);
      const changedWeights = countAllChangedWeights(baseW, w);

      const { mask: _m1, preds: _p1, ...rTestStripped } = rTestEv;
      const { mask: _m2, preds: _p2, ...cleanStripped } = cleanEv;

      return {
        id,
        slotOrder,
        weightsFile,
        weightsSha256,
        writtenAt,
        hiddenDim: w.hiddenDim,
        changedWeights,
        timeSec,
        rTrain: { n: rTrainEv.n, correct: rTrainEv.correct, accuracy: rTrainEv.accuracy },
        rTest: { ...rTestStripped, perBlock },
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
    }

    // 2. Recompute exact Growth CV & wall time (~15s)
    console.log('[2/3] Recovering exact Growth +N CV config...');
    let bestGrowthCfg = { kAdd: 16, lr: 0.005, epochs: 35, score: -Infinity, cvAcc: 0, valAcc: 0 };
    for (const kAdd of [16, 32]) {
      for (const lr of [0.005, 0.01]) {
        const epochs = 35;
        const gA = trainGrowthPlusN({ baseW, name: 'cv_g_a', kAdd, rTrainSamples: cvFoldA, replayCache, replayY, replayTotal, copiesPerSample: 14, epochs, lr, seed: 501 });
        const evB = evalGrowthFromCached(gA.w, cvCacheB.H, cvCacheB.P!, cvArrB.Y, cvFoldB.length);
        const valEvA = evalGrowthFromCached(gA.w, valCleanBaseH, valCleanBaseP, valCleanY, 5000);
        const gB = trainGrowthPlusN({ baseW, name: 'cv_g_b', kAdd, rTrainSamples: cvFoldB, replayCache, replayY, replayTotal, copiesPerSample: 14, epochs, lr, seed: 502 });
        const evA = evalGrowthFromCached(gB.w, cvCacheA.H, cvCacheA.P!, cvArrA.Y, cvFoldA.length);
        const valEvB = evalGrowthFromCached(gB.w, valCleanBaseH, valCleanBaseP, valCleanY, 5000);
        const cvAcc = (evA.correct + evB.correct) / (evA.n + evB.n);
        const valAcc = 0.5 * (valEvA.accuracy + valEvB.accuracy);
        const minClean = valCleanBaseAcc - 0.015;
        const score = valAcc >= minClean ? cvAcc + 0.5 * valAcc : cvAcc - 4.0 * (minClean - valAcc);
        if (score > bestGrowthCfg.score) bestGrowthCfg = { kAdd, lr, epochs, score, cvAcc, valAcc };
      }
    }
    const tGr0 = performance.now();
    trainGrowthPlusN({ baseW, name: 'exp_growth_chk', kAdd: bestGrowthCfg.kAdd, rTrainSamples: rTrain, replayCache, replayY, replayTotal, copiesPerSample: 12, epochs: bestGrowthCfg.epochs, lr: bestGrowthCfg.lr, seed: 616 });
    const growthTimeSec = Number(((performance.now() - tGr0) / 1000).toFixed(3));

    const growthEntry = evaluateModelEntry({
      id: 'exp_growth',
      slotOrder: 6,
      weightsFile: '/weights/v3_r_growth.json',
      weightsSha256: growthSha256,
      writtenAt: growthWrittenAt,
      w: growthW,
      timeSec: growthTimeSec,
    });

    const sgdEntry = evaluateModelEntry({
      id: 'exp_sgd',
      slotOrder: 7,
      weightsFile: '/weights/v3_r_sgd.json',
      weightsSha256: sgdSha256,
      writtenAt: sgdWrittenAt,
      w: sgdW,
      timeSec: 0,
    });

    // Save held-out evals + growth tuning immediately
    const existingPre = JSON.parse(fs.readFileSync(resultsPath, 'utf-8'));
    existingPre.stageStatus = 'STAGE_A_AND_STAGE_B_COMPLETE';
    existingPre.generatedAt = sgdWrittenAt;
    existingPre.tuning.growth = bestGrowthCfg;
    existingPre.models = {
      baseline: existingPre.models.baseline,
      exp_llm_direct: existingPre.models.exp_llm_direct,
      exp_llm_interactive: existingPre.models.exp_llm_interactive,
      exp_llm_interactive_plus: existingPre.models.exp_llm_interactive_plus,
      exp_cwsr: existingPre.models.exp_cwsr,
      exp_growth: growthEntry,
      exp_sgd: sgdEntry,
    };
    fs.writeFileSync(resultsPath, JSON.stringify(existingPre, null, 2));
    console.log(`  Saved held-out evals & Growth CV (${JSON.stringify(bestGrowthCfg)}, t=${growthTimeSec}s)`);
    for (const e of [growthEntry, sgdEntry]) {
      const pb = e.rTest.perBlock;
      console.log(
        `  ${e.slotOrder}. ${e.id.padEnd(11)} | h=${e.hiddenDim} dW=${e.changedWeights} | ` +
        `R_train=${e.rTrain.correct}/${e.rTrain.n} (${(e.rTrain.accuracy*100).toFixed(1)}%) | ` +
        `R_test=${e.rTest.correct}/${e.rTest.n} (${(e.rTest.accuracy*100).toFixed(1)}%, +${e.rTest.flipsFixed}/-${e.rTest.flipsBroken}, p=${e.rTest.mcnemarP?.toExponential(2)}) | ` +
        `b1=${(pb.b1.accuracy*100).toFixed(0)}% b2=${(pb.b2.accuracy*100).toFixed(0)}% b3=${(pb.b3.accuracy*100).toFixed(0)}% b4=${(pb.b4.accuracy*100).toFixed(0)}% | ` +
        `MNIST=${(e.mnistTest.accuracy*100).toFixed(2)}% narrow=${(e.domainMetrics.narrow*100).toFixed(1)}% squashed=${(e.domainMetrics.squashed*100).toFixed(1)}% rot45=${(e.domainMetrics.rot45*100).toFixed(1)}% thick=${(e.domainMetrics.thick*100).toFixed(1)}% | ` +
        `blindOOD=${(e.domainMetrics.blindOod*100).toFixed(1)}% noiseOOD=${(e.domainMetrics.noiseOod*100).toFixed(1)}%`
      );
    }

    // 3a. Match (lr, epochs) against v3_r_sgd.json in a single 10-epoch sweep per LR (checks ep=5 & ep=10)
    console.log('[3a/3] Matching exact (lr, epochs) of v3_r_sgd.json (single 10-epoch pass per lr)...');
    const maxDiffConv1 = (w1: DecodedCnnWeights, w2: DecodedCnnWeights) => {
      let md = 0;
      for (let i = 0; i < w1.conv1W.length; i++) md = Math.max(md, Math.abs(w1.conv1W[i] - w2.conv1W[i]));
      return md;
    };
    const augR = buildAugmentedTrainBatch(rTrain, 12, 333);
    const combCount = augR.count + replayTotal;
    const combX = new Float32Array(combCount * 4096);
    combX.set(augR.X, 0);
    combX.set(replayX, augR.count * 4096);
    const combY = new Uint8Array(combCount);
    combY.set(augR.Y, 0);
    combY.set(replayY, augR.count);

    let matchedLr = 0.0007;
    let matchedEpochs = 10;
    let sgdTimeSec = 100;
    let foundMatch = false;
    for (const lr of [0.0007, 0.0004, 0.001]) {
      if (foundMatch) break;
      const w = cloneCnnWeights(baseW, `chk_${lr}`);
      const scTrain = createCnnTrainScratch(w.hiddenDim, 11, w.c1Channels, w.c2Channels, w.c3Channels);
      const gBuf = createCnnGradBuffers(w.hiddenDim, 11, w.c1Channels, w.c2Channels, w.c3Channels);
      const opt = new CnnAdamOptimizer(w.hiddenDim, 11, w.c1Channels, w.c2Channels, w.c3Channels);
      const rng = mulberry32(333 + 17);
      const order = new Int32Array(combCount);
      for (let i = 0; i < combCount; i++) order[i] = i;
      const tLr0 = performance.now();
      for (let ep = 0; ep < 10; ep++) {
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
        if (ep === 4 || ep === 9) {
          const d = maxDiffConv1(w, sgdW);
          const el = Number(((performance.now() - tLr0) / 1000).toFixed(3));
          console.log(`  lr=${lr} ep=${ep + 1}: maxDiffConv1=${d.toExponential(2)} (${el}s)`);
          if (d < 1e-5) {
            matchedLr = lr;
            matchedEpochs = ep + 1;
            sgdTimeSec = el;
            foundMatch = true;
            break;
          }
        }
      }
    }

    const updated = JSON.parse(fs.readFileSync(resultsPath, 'utf-8'));
    updated.models.exp_sgd.timeSec = sgdTimeSec;
    updated.tuning.sgd = {
      lr: matchedLr,
      epochs: matchedEpochs,
      score: updated.tuning?.sgd?.score ?? 0,
      cvAcc: updated.tuning?.sgd?.cvAcc ?? 0,
      valAcc: updated.tuning?.sgd?.valAcc ?? 0,
      matchedExact: foundMatch,
    };
    fs.writeFileSync(resultsPath, JSON.stringify(updated, null, 2));
    console.log(`  Saved SGD match: lr=${matchedLr}, epochs=${matchedEpochs}, timeSec=${sgdTimeSec}s (exact=${foundMatch})`);
  }

  if (phaseArg === 'all' || phaseArg === 'cv') {
    const existing = JSON.parse(fs.readFileSync(resultsPath, 'utf-8'));
    const matchedLr = existing.tuning?.sgd?.lr ?? 0.0007;
    const matchedEpochs = existing.tuning?.sgd?.epochs ?? 10;
    console.log(`[3b/3] Computing exact 2-fold CV stats for SGD (lr=${matchedLr}, epochs=${matchedEpochs})...`);
    const mA = trainSgdFullCnn({ baseW, name: 'cv_sgd_a', rTrainSamples: cvFoldA, replayX, replayY, replayTotal, copiesPerSample: 14, epochs: matchedEpochs, lr: matchedLr, seed: 301 });
    const evB = evaluateHead(mA.w.headW, mA.w.headb, 96, 11, extractBackboneCache(mA.w, cvArrB.X, cvFoldB.length).H, cvArrB.Y, cvFoldB.length);
    const valEvA = evaluateHead(mA.w.headW, mA.w.headb, 96, 11, extractBackboneCache(mA.w, valCleanX, 5000).H, valCleanY, 5000);
    console.log(`  Fold A done: cvB=${(evB.accuracy * 100).toFixed(1)}%, valA=${(valEvA.accuracy * 100).toFixed(2)}%`);
    const mB = trainSgdFullCnn({ baseW, name: 'cv_sgd_b', rTrainSamples: cvFoldB, replayX, replayY, replayTotal, copiesPerSample: 14, epochs: matchedEpochs, lr: matchedLr, seed: 302 });
    const evA = evaluateHead(mB.w.headW, mB.w.headb, 96, 11, extractBackboneCache(mB.w, cvArrA.X, cvFoldA.length).H, cvArrA.Y, cvFoldA.length);
    const valEvB = evaluateHead(mB.w.headW, mB.w.headb, 96, 11, extractBackboneCache(mB.w, valCleanX, 5000).H, valCleanY, 5000);
    console.log(`  Fold B done: cvA=${(evA.accuracy * 100).toFixed(1)}%, valB=${(valEvB.accuracy * 100).toFixed(2)}%`);

    const sgdCvAcc = (evA.correct + evB.correct) / (evA.n + evB.n);
    const sgdValAcc = 0.5 * (valEvA.accuracy + valEvB.accuracy);
    existing.tuning.sgd = {
      lr: matchedLr,
      epochs: matchedEpochs,
      score: sgdCvAcc + 0.4 * sgdValAcc,
      cvAcc: sgdCvAcc,
      valAcc: sgdValAcc,
    };
    fs.writeFileSync(resultsPath, JSON.stringify(existing, null, 2));
    console.log(`  Saved SGD 2-fold CV: cvAcc=${(sgdCvAcc * 100).toFixed(1)}%, valAcc=${(sgdValAcc * 100).toFixed(2)}%`);
  }

  const wall = ((performance.now() - tStart) / 1000).toFixed(2);
  console.log(`\nfinish_stage_b_eval (${phaseArg}) finished in ${wall}s.`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
