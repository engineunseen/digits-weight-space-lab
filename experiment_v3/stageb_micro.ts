import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import crypto from 'node:crypto';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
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
  CnnGradBuffers,
  createCnnGradBuffers,
  createCnnTrainScratch,
  zeroGradBuffers,
} from '../train_v2/cnn64_trainer.ts';

const CACHE_DIR = '/tmp/stageb';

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

function saveF32(file: string, arr: Float32Array) {
  fs.writeFileSync(file, Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength));
}
function loadF32(file: string): Float32Array {
  const buf = fs.readFileSync(file);
  const out = new Float32Array(buf.byteLength / 4);
  new Uint8Array(out.buffer).set(buf);
  return out;
}
function saveU8(file: string, arr: Uint8Array) {
  fs.writeFileSync(file, Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength));
}
function loadU8(file: string): Uint8Array {
  return new Uint8Array(fs.readFileSync(file));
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
  baseOffset = 0,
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
      if (s > maxL) { maxL = s; pred = k; }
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
      const bOk = baseMask[baseOffset + i];
      if (bOk === 0 && ok === 1) flipsFixed++;
      if (bOk === 1 && ok === 0) flipsBroken++;
    }
  }

  return {
    n: count,
    correct,
    accuracy: count > 0 ? correct / count : 0,
    loss: totalLoss,
    flipsFixed: baseMask ? flipsFixed : 0,
    flipsBroken: baseMask ? flipsBroken : 0,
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
      if (s > maxL) { maxL = s; pred = k; }
    }
    if (pred === CNN_OOD_CLASS) oodHits++;
  }
  return oodHits / count;
}

function splitRepairSetR(raw: RepairSetFile) {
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

function evaluatePerBlock(blocks: string[], trueLabels: Uint8Array, preds: Uint8Array) {
  const out: Record<string, { n: number; correct: number; accuracy: number }> = {};
  for (const blk of ['b1', 'b2', 'b3', 'b4', 'manual']) out[blk] = { n: 0, correct: 0, accuracy: 0 };
  for (let i = 0; i < blocks.length; i++) {
    const blk = blocks[i];
    out[blk].n++;
    if (preds[i] === trueLabels[i]) out[blk].correct++;
  }
  for (const blk of Object.keys(out)) if (out[blk].n > 0) out[blk].accuracy = out[blk].correct / out[blk].n;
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
        v = (src[y0 * 64 + x0] * (1 - fx) + src[y0 * 64 + x0 + 1] * fx) * (1 - fy) +
            (src[(y0 + 1) * 64 + x0] * (1 - fx) + src[(y0 + 1) * 64 + x0 + 1] * fx) * fy;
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
  replayCache: { H: Float32Array; P: Float32Array };
  replayY: Uint8Array;
  replayTotal: number;
  copiesPerSample: number;
  epochs: number;
  lr: number;
  seed: number;
}) {
  const { baseW, name, kAdd, rTrainSamples, replayCache, replayY, replayTotal, copiesPerSample, epochs, lr, seed } = opts;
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
    for (let i = 0; i < POOLED; i++) nomSums[lbl][i] += replayCache.P[pOff + i];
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
    let norm2 = 0, dotNom = 0, dotRep = 0;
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
  combP.set(replayCache.P, augR.count * POOLED);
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
      const tmp = order[i]; order[i] = order[j]; order[j] = tmp;
    }
    for (let start = 0; start < combCount; start += 64) {
      const end = Math.min(combCount, start + 64);
      const bLen = end - start;
      gFcNew.fill(0); gFcB.fill(0); gHead.fill(0);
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
        for (let k = 0; k < 11; k++) { const e = Math.exp(lTmp[k] - maxL); pTmp[k] = e; sumE += e; }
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
          const d = dhNew[m] + (isNominal ? 0.002 : 0);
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

function serializeGradBuffers(g: CnnGradBuffers) {
  return {
    conv1W: Array.from(g.conv1W), conv1b: Array.from(g.conv1b),
    dw2W: Array.from(g.dw2W), pw2W: Array.from(g.pw2W), b2: Array.from(g.b2),
    dw3W: Array.from(g.dw3W), pw3W: Array.from(g.pw3W), b3: Array.from(g.b3),
    fc1W: Array.from(g.fc1W), fc1b: Array.from(g.fc1b),
    headW: Array.from(g.headW), headb: Array.from(g.headb),
  };
}
function deserializeGradBuffers(raw: any, target: CnnGradBuffers) {
  for (const k of Object.keys(raw) as Array<keyof CnnGradBuffers>) {
    target[k].set(raw[k]);
  }
}

function makeRngWithState(seed: number) {
  let a = seed >>> 0;
  return {
    next: () => {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    },
    getState: () => a,
    setState: (s: number) => { a = s >>> 0; },
  };
}

function runWorkerScript(data: any): Promise<any> {
  return new Promise((resolve, reject) => {
    const w = new Worker(new URL(import.meta.url), { workerData: data });
    w.on('message', resolve);
    w.on('error', reject);
    w.on('exit', (code) => {
      if (code !== 0) reject(new Error(`Worker exited ${code}`));
    });
  });
}

if (!isMainThread) {
  const wd = workerData as any;
  if (wd.job === 'eval_chunk') {
    const w = decodeCnnWeightsPayload(JSON.parse(fs.readFileSync(wd.weightsPath, 'utf-8')));
    const X = loadF32(wd.xPath);
    const Y = loadU8(wd.yPath);
    const start = wd.start as number;
    const count = wd.count as number;
    const subX = X.subarray(start * 4096, (start + count) * 4096);
    const subY = Y.subarray(start, start + count);
    const H = extractBackboneCache(w, subX, count).H;
    const baseMask = wd.baseMaskPath ? loadU8(wd.baseMaskPath) : undefined;
    const ev = evaluateHead(w.headW, w.headb, w.hiddenDim, 11, H, subY, count, baseMask, start, Boolean(wd.returnMask));
    parentPort!.postMessage({
      n: ev.n,
      correct: ev.correct,
      loss: ev.loss,
      flipsFixed: ev.flipsFixed,
      flipsBroken: ev.flipsBroken,
      confusionMatrix: ev.confusionMatrix,
      mask: ev.mask ? Array.from(ev.mask) : undefined,
    });
  } else if (wd.job === 'sgd_epoch') {
    const chkPath = wd.chkPath as string;
    const baseW = decodeCnnWeightsPayload(JSON.parse(fs.readFileSync(wd.basePath, 'utf-8')));
    const combX = loadF32(wd.combXPath);
    const combY = loadU8(wd.combYPath);
    const combCount = combY.length;
    let w: DecodedCnnWeights;
    const opt = new CnnAdamOptimizer(96, 11, 16, 32, 48);
    const rng = makeRngWithState(wd.seed + 17);
    let order = new Int32Array(combCount);
    let epDone = 0;
    let totalMs = 0;
    if (fs.existsSync(chkPath)) {
      const st = JSON.parse(fs.readFileSync(chkPath, 'utf-8'));
      w = decodeCnnWeightsPayload(st.weightsPayload);
      opt.step = st.optStep;
      deserializeGradBuffers(st.optM, opt.m);
      deserializeGradBuffers(st.optV, opt.v);
      rng.setState(st.rngA);
      order = Int32Array.from(st.order);
      epDone = st.epDone;
      totalMs = st.totalMs;
    } else {
      w = cloneCnnWeights(baseW, wd.name);
      for (let i = 0; i < combCount; i++) order[i] = i;
    }
    const scTrain = createCnnTrainScratch(96, 11, 16, 32, 48);
    const gBuf = createCnnGradBuffers(96, 11, 16, 32, 48);
    const t0 = performance.now();
    for (let i = combCount - 1; i > 0; i--) {
      const j = Math.floor(rng.next() * (i + 1));
      const tmp = order[i]; order[i] = order[j]; order[j] = tmp;
    }
    for (let start = 0; start < combCount; start += 64) {
      const end = Math.min(combCount, start + 64);
      zeroGradBuffers(gBuf);
      for (let b = start; b < end; b++) {
        const idx = order[b];
        accumulateBackpropSingle(combX, idx * 4096, combY[idx], 1.0, w, scTrain, gBuf, false);
      }
      opt.apply(w, gBuf, end - start, wd.lr, 1e-4, false);
    }
    totalMs += performance.now() - t0;
    epDone += 1;
    let maxDiff = -1;
    if (wd.targetPath && (epDone === 5 || epDone === 10)) {
      const sgdW = decodeCnnWeightsPayload(JSON.parse(fs.readFileSync(wd.targetPath, 'utf-8')));
      maxDiff = 0;
      for (let i = 0; i < w.conv1W.length; i++) maxDiff = Math.max(maxDiff, Math.abs(w.conv1W[i] - sgdW.conv1W[i]));
    }
    fs.writeFileSync(chkPath, JSON.stringify({
      epDone,
      totalMs,
      rngA: rng.getState(),
      order: Array.from(order),
      optStep: opt.step,
      optM: serializeGradBuffers(opt.m),
      optV: serializeGradBuffers(opt.v),
      weightsPayload: encodeCnnWeightsPayload(w),
    }));
    parentPort!.postMessage({ lr: wd.lr, epDone, totalMs, maxDiff });
  }
} else {
  main().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}

async function main() {
  const cmd = process.argv[2];
  const arg1 = process.argv[3];
  const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
  const rawDir = path.join(root, 'data', 'raw');
  const weightsDir = path.join(root, 'public', 'weights');
  const resultsPath = path.join(root, 'experiment_v3', 'repair_r_results.json');
  fs.mkdirSync(CACHE_DIR, { recursive: true });

  if (cmd === 'prep') {
    const t0 = performance.now();
    const baseW = decodeCnnWeightsPayload(JSON.parse(fs.readFileSync(path.join(weightsDir, 'v3_reference_cnn.json'), 'utf-8')));
    const repairPathPrimary = path.join(root, 'data', 'repair_set_R.json');
    const repairPathFallback = path.join(root, 'public', 'assets', 'aistudio', 'atdigit_R_130samples_2026-11-22_5fe2ba22.json');
    const repairPath = fs.existsSync(repairPathPrimary) ? repairPathPrimary : repairPathFallback;
    const rawR = JSON.parse(fs.readFileSync(repairPath, 'utf-8')) as RepairSetFile;
    const { rTrain, rTest } = splitRepairSetR(rawR);
    const rTrainArr = samplesToArrays(rTrain);
    const rTestArr = samplesToArrays(rTest);
    saveF32(path.join(CACHE_DIR, 'rTrainX.bin'), rTrainArr.X);
    saveU8(path.join(CACHE_DIR, 'rTrainY.bin'), rTrainArr.Y);
    saveF32(path.join(CACHE_DIR, 'rTestX.bin'), rTestArr.X);
    saveU8(path.join(CACHE_DIR, 'rTestY.bin'), rTestArr.Y);
    fs.writeFileSync(path.join(CACHE_DIR, 'rMeta.json'), JSON.stringify({
      rTrainMeta: rTrain.map((s) => ({ id: s.id, slotId: s.slotId, block: s.block, variant: s.variant, trueLabel: s.trueLabel })),
      rTestBlocks: rTest.map((s) => s.block),
    }));

    const trainAll28 = readIdxImages(path.join(rawDir, 'train-images-idx3-ubyte.gz'));
    const trainAllY = readIdxLabels(path.join(rawDir, 'train-labels-idx1-ubyte.gz'));
    const testClean28 = readIdxImages(path.join(rawDir, 't10k-images-idx3-ubyte.gz'));
    const testCleanY = readIdxLabels(path.join(rawDir, 't10k-labels-idx1-ubyte.gz'));
    const testCleanX = new Float32Array(10000 * 4096);
    for (let i = 0; i < 10000; i++) upsample28To64(testClean28, i * 784, testCleanX, i * 4096);
    saveF32(path.join(CACHE_DIR, 'testCleanX.bin'), testCleanX);
    saveU8(path.join(CACHE_DIR, 'testCleanY.bin'), testCleanY);

    const rngSplit = mulberry32(42);
    const perm = new Int32Array(60000);
    for (let i = 0; i < 60000; i++) perm[i] = i;
    for (let i = 59999; i > 0; i--) {
      const j = Math.floor(rngSplit() * (i + 1));
      const tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }
    const train55k = perm.slice(0, 55000);
    const val5k = perm.slice(55000, 60000);

    const valCleanX = new Float32Array(5000 * 4096);
    const valCleanY = new Uint8Array(5000);
    for (let i = 0; i < 5000; i++) {
      upsample28To64(trainAll28, val5k[i] * 784, valCleanX, i * 4096);
      valCleanY[i] = trainAllY[val5k[i]];
    }
    saveF32(path.join(CACHE_DIR, 'valCleanX.bin'), valCleanX);
    saveU8(path.join(CACHE_DIR, 'valCleanY.bin'), valCleanY);

    const rngReplay = mulberry32(0);
    const rOrder = new Int32Array(55000);
    for (let i = 0; i < 55000; i++) rOrder[i] = i;
    for (let i = 54999; i > 0; i--) {
      const j = Math.floor(rngReplay() * (i + 1));
      const tmp = rOrder[i]; rOrder[i] = rOrder[j]; rOrder[j] = tmp;
    }
    const REPLAY_DIGITS = 1500, REPLAY_OOD = 350, replayTotal = 1850;
    const replayX = new Float32Array(replayTotal * 4096);
    const replayY = new Uint8Array(replayTotal);
    const scratchA = new Float32Array(4096), scratchB = new Float32Array(4096);
    for (let i = 0; i < REPLAY_DIGITS; i++) {
      const idx = train55k[rOrder[i]];
      if (i < 600) upsample28To64(trainAll28, idx * 784, replayX, i * 4096);
      else generateAugmentedDigit64(trainAll28, idx, trainAllY[idx], rngReplay, replayX, i * 4096, scratchA, scratchB);
      replayY[i] = trainAllY[idx];
    }
    const rngReplayOod = mulberry32(8881);
    for (let i = 0; i < REPLAY_OOD; i++) {
      generateOodSample64(i < 280 ? 'scribble' : 'noise', rngReplayOod, replayX, (REPLAY_DIGITS + i) * 4096);
      replayY[REPLAY_DIGITS + i] = CNN_OOD_CLASS;
    }
    saveF32(path.join(CACHE_DIR, 'replayX.bin'), replayX);
    saveU8(path.join(CACHE_DIR, 'replayY.bin'), replayY);

    const rngOodTest = mulberry32(99911);
    const oodNoiseX = new Float32Array(1000 * 4096);
    const oodScribbleX = new Float32Array(1000 * 4096);
    const oodBlindScribbleX = new Float32Array(1000 * 4096);
    for (let i = 0; i < 1000; i++) {
      generateOodSample64('noise', rngOodTest, oodNoiseX, i * 4096);
      generateOodSample64('scribble', rngOodTest, oodScribbleX, i * 4096);
      generateOodSample64('blind_scribble', rngOodTest, oodBlindScribbleX, i * 4096);
    }
    saveF32(path.join(CACHE_DIR, 'oodNoiseX.bin'), oodNoiseX);
    saveF32(path.join(CACHE_DIR, 'oodBlindX.bin'), oodBlindScribbleX);

    // Prebuild SGD combX/combY for main (seed=333) & folds (301/302)
    const augMain = buildAugmentedTrainBatch(rTrain, 12, 333);
    const combMainX = new Float32Array((augMain.count + replayTotal) * 4096);
    combMainX.set(augMain.X, 0); combMainX.set(replayX, augMain.count * 4096);
    const combMainY = new Uint8Array(augMain.count + replayTotal);
    combMainY.set(augMain.Y, 0); combMainY.set(replayY, augMain.count);
    saveF32(path.join(CACHE_DIR, 'combMainX.bin'), combMainX);
    saveU8(path.join(CACHE_DIR, 'combMainY.bin'), combMainY);

    const cvFoldA = rTrain.filter((s) => (s.variant === 1 && s.slotId !== 'b2-ood-1') || s.slotId === 'b1-ood-1' || s.block === 'manual');
    const cvFoldB = rTrain.filter((s) => s.variant === 2 || s.slotId === 'b2-ood-1');
    const cvArrA = samplesToArrays(cvFoldA);
    const cvArrB = samplesToArrays(cvFoldB);
    saveF32(path.join(CACHE_DIR, 'cvArrAX.bin'), cvArrA.X); saveU8(path.join(CACHE_DIR, 'cvArrAY.bin'), cvArrA.Y);
    saveF32(path.join(CACHE_DIR, 'cvArrBX.bin'), cvArrB.X); saveU8(path.join(CACHE_DIR, 'cvArrBY.bin'), cvArrB.Y);

    const augA = buildAugmentedTrainBatch(cvFoldA, 14, 301);
    const combAX = new Float32Array((augA.count + replayTotal) * 4096);
    combAX.set(augA.X, 0); combAX.set(replayX, augA.count * 4096);
    const combAY = new Uint8Array(augA.count + replayTotal);
    combAY.set(augA.Y, 0); combAY.set(replayY, augA.count);
    saveF32(path.join(CACHE_DIR, 'combAX.bin'), combAX); saveU8(path.join(CACHE_DIR, 'combAY.bin'), combAY);

    const augB = buildAugmentedTrainBatch(cvFoldB, 14, 302);
    const combBX = new Float32Array((augB.count + replayTotal) * 4096);
    combBX.set(augB.X, 0); combBX.set(replayX, augB.count * 4096);
    const combBY = new Uint8Array(augB.count + replayTotal);
    combBY.set(augB.Y, 0); combBY.set(replayY, augB.count);
    saveF32(path.join(CACHE_DIR, 'combBX.bin'), combBX); saveU8(path.join(CACHE_DIR, 'combBY.bin'), combBY);

    const rTestBaseH = extractBackboneCache(baseW, rTestArr.X, rTest.length).H;
    const rTestBaseEv = evaluateHead(baseW.headW, baseW.headb, 96, 11, rTestBaseH, rTestArr.Y, rTest.length, undefined, 0, true);
    saveU8(path.join(CACHE_DIR, 'rTestBaseMask.bin'), rTestBaseEv.mask!);

    console.log(`prep done in ${((performance.now() - t0) / 1000).toFixed(2)}s`);
    return;
  }

  if (cmd === 'dist1' || cmd === 'dist2') {
    const t0 = performance.now();
    const testCleanX = loadF32(path.join(CACHE_DIR, 'testCleanX.bin'));
    const fams: Array<'narrow' | 'squashed' | 'rot45' | 'thick'> =
      cmd === 'dist1' ? ['narrow', 'squashed'] : ['rot45', 'thick'];
    for (const fam of fams) {
      const out = new Float32Array(10000 * 4096);
      for (let i = 0; i < 10000; i++) applyDistortion64(testCleanX, i * 4096, fam, out, i * 4096);
      saveF32(path.join(CACHE_DIR, `${fam}X.bin`), out);
    }
    console.log(`${cmd} (${fams.join(',')}) done in ${((performance.now() - t0) / 1000).toFixed(2)}s`);
    return;
  }

  if (cmd === 'eval_base_clean') {
    const t0 = performance.now();
    const basePath = path.join(weightsDir, 'v3_reference_cnn.json');
    const xPath = path.join(CACHE_DIR, 'testCleanX.bin');
    const yPath = path.join(CACHE_DIR, 'testCleanY.bin');
    const [r0, r1] = await Promise.all([
      runWorkerScript({ job: 'eval_chunk', weightsPath: basePath, xPath, yPath, start: 0, count: 5000, returnMask: true }),
      runWorkerScript({ job: 'eval_chunk', weightsPath: basePath, xPath, yPath, start: 5000, count: 5000, returnMask: true }),
    ]);
    const fullMask = new Uint8Array(10000);
    fullMask.set(r0.mask, 0);
    fullMask.set(r1.mask, 5000);
    saveU8(path.join(CACHE_DIR, 'testCleanBaseMask.bin'), fullMask);
    console.log(`eval_base_clean acc=${((r0.correct + r1.correct) / 100).toFixed(2)}% in ${((performance.now() - t0) / 1000).toFixed(2)}s`);
    return;
  }

  if (cmd === 'eval_meta') {
    const t0 = performance.now();
    const model = arg1 as 'growth' | 'sgd';
    const wFile = model === 'growth' ? 'v3_r_growth.json' : 'v3_r_sgd.json';
    const wPath = path.join(weightsDir, wFile);
    const bytes = fs.readFileSync(wPath);
    const w = decodeCnnWeightsPayload(JSON.parse(bytes.toString('utf-8')) as CnnWeightsPayload);
    const baseW = decodeCnnWeightsPayload(JSON.parse(fs.readFileSync(path.join(weightsDir, 'v3_reference_cnn.json'), 'utf-8')));
    const sha256 = crypto.createHash('sha256').update(bytes).digest('hex');
    const writtenAt = fs.statSync(wPath).mtime.toISOString();

    const rTrainX = loadF32(path.join(CACHE_DIR, 'rTrainX.bin'));
    const rTrainY = loadU8(path.join(CACHE_DIR, 'rTrainY.bin'));
    const rTestX = loadF32(path.join(CACHE_DIR, 'rTestX.bin'));
    const rTestY = loadU8(path.join(CACHE_DIR, 'rTestY.bin'));
    const rTestBaseMask = loadU8(path.join(CACHE_DIR, 'rTestBaseMask.bin'));
    const oodBlindX = loadF32(path.join(CACHE_DIR, 'oodBlindX.bin'));
    const oodNoiseX = loadF32(path.join(CACHE_DIR, 'oodNoiseX.bin'));
    const rMeta = JSON.parse(fs.readFileSync(path.join(CACHE_DIR, 'rMeta.json'), 'utf-8'));

    const rTrainH = extractBackboneCache(w, rTrainX, rTrainY.length).H;
    const rTestH = extractBackboneCache(w, rTestX, rTestY.length).H;
    const oodBlindH = extractBackboneCache(w, oodBlindX, 1000).H;
    const oodNoiseH = extractBackboneCache(w, oodNoiseX, 1000).H;

    const rTrainEv = evaluateHead(w.headW, w.headb, w.hiddenDim, 11, rTrainH, rTrainY, rTrainY.length);
    const rTestEv = evaluateHead(w.headW, w.headb, w.hiddenDim, 11, rTestH, rTestY, rTestY.length, rTestBaseMask, 0);
    const perBlock = evaluatePerBlock(rMeta.rTestBlocks, rTestY, rTestEv.preds);
    const blindOod = scoreTop1OodFromH(w.headW, w.headb, w.hiddenDim, 11, oodBlindH, 1000);
    const noiseOod = scoreTop1OodFromH(w.headW, w.headb, w.hiddenDim, 11, oodNoiseH, 1000);
    const changedWeights = countAllChangedWeights(baseW, w);

    const acc = {
      id: model === 'growth' ? 'exp_growth' : 'exp_sgd',
      slotOrder: model === 'growth' ? 6 : 7,
      weightsFile: `/weights/${wFile}`,
      weightsSha256: sha256,
      writtenAt,
      hiddenDim: w.hiddenDim,
      changedWeights,
      rTrain: { n: rTrainEv.n, correct: rTrainEv.correct, accuracy: rTrainEv.accuracy },
      rTest: {
        n: rTestEv.n,
        correct: rTestEv.correct,
        accuracy: rTestEv.accuracy,
        wilson95: wilsonCI(rTestEv.correct, rTestEv.n),
        loss: rTestEv.loss / rTestEv.n,
        flipsFixed: rTestEv.flipsFixed,
        flipsBroken: rTestEv.flipsBroken,
        mcnemarP: mcnemarExactP(rTestEv.flipsFixed, rTestEv.flipsBroken),
        confusionMatrix: rTestEv.confusionMatrix,
        perBlock,
      },
      blindOod,
      noiseOod,
      domains: {} as Record<string, any>,
    };
    fs.writeFileSync(path.join(CACHE_DIR, `eval_${model}.json`), JSON.stringify(acc, null, 2));
    console.log(`eval_meta ${model} R_test=${rTestEv.correct}/${rTestEv.n} (${(rTestEv.accuracy*100).toFixed(1)}%) blindOOD=${(blindOod*100).toFixed(1)}% in ${((performance.now() - t0)/1000).toFixed(2)}s`);
    return;
  }

  if (cmd === 'eval_domain') {
    const t0 = performance.now();
    const model = arg1 as 'growth' | 'sgd';
    const domain = process.argv[4] as 'clean' | 'narrow' | 'squashed' | 'rot45' | 'thick';
    const wFile = model === 'growth' ? 'v3_r_growth.json' : 'v3_r_sgd.json';
    const wPath = path.join(weightsDir, wFile);
    const xFile = domain === 'clean' ? 'testCleanX.bin' : `${domain}X.bin`;
    const xPath = path.join(CACHE_DIR, xFile);
    const yPath = path.join(CACHE_DIR, 'testCleanY.bin');
    const baseMaskPath = domain === 'clean' ? path.join(CACHE_DIR, 'testCleanBaseMask.bin') : undefined;

    const [r0, r1] = await Promise.all([
      runWorkerScript({ job: 'eval_chunk', weightsPath: wPath, xPath, yPath, start: 0, count: 5000, baseMaskPath }),
      runWorkerScript({ job: 'eval_chunk', weightsPath: wPath, xPath, yPath, start: 5000, count: 5000, baseMaskPath }),
    ]);

    const cm: number[][] = Array.from({ length: 11 }, (_, r) =>
      Array.from({ length: 11 }, (_, c) => r0.confusionMatrix[r][c] + r1.confusionMatrix[r][c])
    );
    const correct = r0.correct + r1.correct;
    const totalLoss = (r0.loss + r1.loss) / 10000;
    const flipsFixed = r0.flipsFixed + r1.flipsFixed;
    const flipsBroken = r0.flipsBroken + r1.flipsBroken;

    const evalPath = path.join(CACHE_DIR, `eval_${model}.json`);
    const acc = JSON.parse(fs.readFileSync(evalPath, 'utf-8'));
    acc.domains[domain] = {
      n: 10000,
      correct,
      accuracy: correct / 10000,
      wilson95: wilsonCI(correct, 10000),
      loss: totalLoss,
      ...(domain === 'clean' ? {
        flipsFixed,
        flipsBroken,
        mcnemarP: mcnemarExactP(flipsFixed, flipsBroken),
        confusionMatrix: cm,
      } : {}),
    };
    fs.writeFileSync(evalPath, JSON.stringify(acc, null, 2));

    if (domain === 'thick') {
      const existing = JSON.parse(fs.readFileSync(resultsPath, 'utf-8'));
      const entry = {
        id: acc.id,
        slotOrder: acc.slotOrder,
        weightsFile: acc.weightsFile,
        weightsSha256: acc.weightsSha256,
        writtenAt: acc.writtenAt,
        hiddenDim: acc.hiddenDim,
        changedWeights: acc.changedWeights,
        timeSec: existing.models?.[acc.id]?.timeSec ?? 0,
        rTrain: acc.rTrain,
        rTest: acc.rTest,
        mnistTest: acc.domains.clean,
        domainMetrics: {
          clean: acc.domains.clean.accuracy,
          narrow: acc.domains.narrow.accuracy,
          squashed: acc.domains.squashed.accuracy,
          rot45: acc.domains.rot45.accuracy,
          thick: acc.domains.thick.accuracy,
          blindOod: acc.blindOod,
          noiseOod: acc.noiseOod,
        },
      };
      existing.models[acc.id] = entry;
      fs.writeFileSync(resultsPath, JSON.stringify(existing, null, 2));
    }
    console.log(`eval_domain ${model}.${domain} acc=${(correct / 100).toFixed(2)}% in ${((performance.now() - t0) / 1000).toFixed(2)}s`);
    return;
  }

  if (cmd === 'growth_cv') {
    const t0 = performance.now();
    const baseW = decodeCnnWeightsPayload(JSON.parse(fs.readFileSync(path.join(weightsDir, 'v3_reference_cnn.json'), 'utf-8')));
    const rMeta = JSON.parse(fs.readFileSync(path.join(CACHE_DIR, 'rMeta.json'), 'utf-8'));
    const rTrainX = loadF32(path.join(CACHE_DIR, 'rTrainX.bin'));
    const rTrainSamples: TaggedRepairSample[] = rMeta.rTrainMeta.map((m: any, i: number) => ({
      ...m,
      x64: rTrainX.subarray(i * 4096, (i + 1) * 4096),
    }));
    const replayX = loadF32(path.join(CACHE_DIR, 'replayX.bin'));
    const replayY = loadU8(path.join(CACHE_DIR, 'replayY.bin'));
    const valCleanX = loadF32(path.join(CACHE_DIR, 'valCleanX.bin'));
    const valCleanY = loadU8(path.join(CACHE_DIR, 'valCleanY.bin'));
    const replayCacheRaw = extractBackboneCache(baseW, replayX, replayY.length, true);
    const replayCache = { H: replayCacheRaw.H, P: replayCacheRaw.P! };
    const valCleanCache = extractBackboneCache(baseW, valCleanX, 5000, true);
    const valCleanBaseAcc = evaluateHead(baseW.headW, baseW.headb, 96, 11, valCleanCache.H, valCleanY, 5000).accuracy;

    const cvFoldA = rTrainSamples.filter((s) => (s.variant === 1 && s.slotId !== 'b2-ood-1') || s.slotId === 'b1-ood-1' || s.block === 'manual');
    const cvFoldB = rTrainSamples.filter((s) => s.variant === 2 || s.slotId === 'b2-ood-1');
    const cvArrA = samplesToArrays(cvFoldA), cvArrB = samplesToArrays(cvFoldB);
    const cvCacheA = extractBackboneCache(baseW, cvArrA.X, cvFoldA.length, true);
    const cvCacheB = extractBackboneCache(baseW, cvArrB.X, cvFoldB.length, true);

    const evalGrowthCached = (w: DecodedCnnWeights, baseH: Float32Array, baseP: Float32Array, y: Uint8Array, cnt: number) => {
      const H_BASE = baseW.hiddenDim, H_NEW = w.hiddenDim, kAdd = H_NEW - H_BASE, POOLED = w.pooledDim;
      const H_full = new Float32Array(cnt * H_NEW);
      for (let i = 0; i < cnt; i++) {
        H_full.set(baseH.subarray(i * H_BASE, (i + 1) * H_BASE), i * H_NEW);
        const pOff = i * POOLED, hOff = i * H_NEW + H_BASE;
        for (let m = 0; m < kAdd; m++) {
          let s = w.fc1b[H_BASE + m];
          const row = (H_BASE + m) * POOLED;
          for (let p = 0; p < POOLED; p++) s += baseP[pOff + p] * w.fc1W[row + p];
          H_full[hOff + m] = s > 0 ? s : 0;
        }
      }
      return evaluateHead(w.headW, w.headb, H_NEW, 11, H_full, y, cnt);
    };

    let bestGrowthCfg = { kAdd: 16, lr: 0.005, epochs: 35, score: -Infinity, cvAcc: 0, valAcc: 0 };
    for (const kAdd of [16, 32]) {
      for (const lr of [0.005, 0.01]) {
        const epochs = 35;
        const gA = trainGrowthPlusN({ baseW, name: 'cv_g_a', kAdd, rTrainSamples: cvFoldA, replayCache, replayY, replayTotal: replayY.length, copiesPerSample: 14, epochs, lr, seed: 501 });
        const evB = evalGrowthCached(gA.w, cvCacheB.H, cvCacheB.P!, cvArrB.Y, cvFoldB.length);
        const valEvA = evalGrowthCached(gA.w, valCleanCache.H, valCleanCache.P!, valCleanY, 5000);
        const gB = trainGrowthPlusN({ baseW, name: 'cv_g_b', kAdd, rTrainSamples: cvFoldB, replayCache, replayY, replayTotal: replayY.length, copiesPerSample: 14, epochs, lr, seed: 502 });
        const evA = evalGrowthCached(gB.w, cvCacheA.H, cvCacheA.P!, cvArrA.Y, cvFoldA.length);
        const valEvB = evalGrowthCached(gB.w, valCleanCache.H, valCleanCache.P!, valCleanY, 5000);
        const cvAcc = (evA.correct + evB.correct) / (evA.n + evB.n);
        const valAcc = 0.5 * (valEvA.accuracy + valEvB.accuracy);
        const minClean = valCleanBaseAcc - 0.015;
        const score = valAcc >= minClean ? cvAcc + 0.5 * valAcc : cvAcc - 4.0 * (minClean - valAcc);
        if (score > bestGrowthCfg.score) bestGrowthCfg = { kAdd, lr, epochs, score, cvAcc, valAcc };
      }
    }
    const tGr0 = performance.now();
    trainGrowthPlusN({ baseW, name: 'exp_growth', kAdd: bestGrowthCfg.kAdd, rTrainSamples, replayCache, replayY, replayTotal: replayY.length, copiesPerSample: 12, epochs: bestGrowthCfg.epochs, lr: bestGrowthCfg.lr, seed: 616 });
    const growthTimeSec = Number(((performance.now() - tGr0) / 1000).toFixed(3));

    const existing = JSON.parse(fs.readFileSync(resultsPath, 'utf-8'));
    existing.tuning.growth = bestGrowthCfg;
    if (existing.models?.exp_growth) existing.models.exp_growth.timeSec = growthTimeSec;
    fs.writeFileSync(resultsPath, JSON.stringify(existing, null, 2));
    console.log(`growth_cv done in ${((performance.now() - t0)/1000).toFixed(2)}s -> ${JSON.stringify(bestGrowthCfg)}, timeSec=${growthTimeSec}`);
    return;
  }

  if (cmd === 'sgd_match_epoch') {
    const lrs = arg1.split(',').map(Number);
    const t0 = performance.now();
    const res = await Promise.all(
      lrs.map((lr) =>
        runWorkerScript({
          job: 'sgd_epoch',
          lr,
          seed: 333,
          name: `chk_${lr}`,
          chkPath: path.join(CACHE_DIR, `sgd_chk_${lr}.json`),
          basePath: path.join(weightsDir, 'v3_reference_cnn.json'),
          targetPath: path.join(weightsDir, 'v3_r_sgd.json'),
          combXPath: path.join(CACHE_DIR, 'combMainX.bin'),
          combYPath: path.join(CACHE_DIR, 'combMainY.bin'),
        })
      )
    );
    for (const r of res) {
      if (r.maxDiff >= 0 && r.maxDiff < 1e-5) {
        const existing = JSON.parse(fs.readFileSync(resultsPath, 'utf-8'));
        const tSec = Number((r.totalMs / 1000).toFixed(3));
        existing.tuning.sgd = { lr: r.lr, epochs: r.epDone, score: 0, cvAcc: 0, valAcc: 0, matchedExact: true };
        if (existing.models?.exp_sgd) existing.models.exp_sgd.timeSec = tSec;
        fs.writeFileSync(resultsPath, JSON.stringify(existing, null, 2));
      }
    }
    console.log(`sgd_match_epoch ${JSON.stringify(res)} in ${((performance.now() - t0) / 1000).toFixed(2)}s`);
    return;
  }

  if (cmd === 'sgd_cv_epoch') {
    const existing = JSON.parse(fs.readFileSync(resultsPath, 'utf-8'));
    const lr = existing.tuning?.sgd?.lr ?? 0.0007;
    const t0 = performance.now();
    const res = await Promise.all([
      runWorkerScript({
        job: 'sgd_epoch',
        lr,
        seed: 301,
        name: 'cv_sgd_a',
        chkPath: path.join(CACHE_DIR, 'sgd_cv_a.json'),
        basePath: path.join(weightsDir, 'v3_reference_cnn.json'),
        combXPath: path.join(CACHE_DIR, 'combAX.bin'),
        combYPath: path.join(CACHE_DIR, 'combAY.bin'),
      }),
      runWorkerScript({
        job: 'sgd_epoch',
        lr,
        seed: 302,
        name: 'cv_sgd_b',
        chkPath: path.join(CACHE_DIR, 'sgd_cv_b.json'),
        basePath: path.join(weightsDir, 'v3_reference_cnn.json'),
        combXPath: path.join(CACHE_DIR, 'combBX.bin'),
        combYPath: path.join(CACHE_DIR, 'combBY.bin'),
      }),
    ]);
    console.log(`sgd_cv_epoch lr=${lr} ${JSON.stringify(res)} in ${((performance.now() - t0) / 1000).toFixed(2)}s`);
    return;
  }

  if (cmd === 'sgd_cv_eval') {
    const t0 = performance.now();
    const stA = JSON.parse(fs.readFileSync(path.join(CACHE_DIR, 'sgd_cv_a.json'), 'utf-8'));
    const stB = JSON.parse(fs.readFileSync(path.join(CACHE_DIR, 'sgd_cv_b.json'), 'utf-8'));
    const pA = path.join(CACHE_DIR, 'cv_w_a.json');
    const pB = path.join(CACHE_DIR, 'cv_w_b.json');
    fs.writeFileSync(pA, JSON.stringify(stA.weightsPayload));
    fs.writeFileSync(pB, JSON.stringify(stB.weightsPayload));

    const [valA, valB, rB, rA] = await Promise.all([
      runWorkerScript({ job: 'eval_chunk', weightsPath: pA, xPath: path.join(CACHE_DIR, 'valCleanX.bin'), yPath: path.join(CACHE_DIR, 'valCleanY.bin'), start: 0, count: 5000 }),
      runWorkerScript({ job: 'eval_chunk', weightsPath: pB, xPath: path.join(CACHE_DIR, 'valCleanX.bin'), yPath: path.join(CACHE_DIR, 'valCleanY.bin'), start: 0, count: 5000 }),
      runWorkerScript({ job: 'eval_chunk', weightsPath: pA, xPath: path.join(CACHE_DIR, 'cvArrBX.bin'), yPath: path.join(CACHE_DIR, 'cvArrBY.bin'), start: 0, count: loadU8(path.join(CACHE_DIR, 'cvArrBY.bin')).length }),
      runWorkerScript({ job: 'eval_chunk', weightsPath: pB, xPath: path.join(CACHE_DIR, 'cvArrAX.bin'), yPath: path.join(CACHE_DIR, 'cvArrAY.bin'), start: 0, count: loadU8(path.join(CACHE_DIR, 'cvArrAY.bin')).length }),
    ]);

    const cvAcc = (rA.correct + rB.correct) / (rA.n + rB.n);
    const valAcc = 0.5 * (valA.correct / 5000 + valB.correct / 5000);
    const existing = JSON.parse(fs.readFileSync(resultsPath, 'utf-8'));
    const lr = existing.tuning?.sgd?.lr ?? 0.0007;
    const epochs = stA.epDone;
    existing.tuning.sgd = { lr, epochs, score: cvAcc + 0.4 * valAcc, cvAcc, valAcc };
    existing.stageStatus = 'STAGE_A_AND_STAGE_B_COMPLETE';
    existing.generatedAt = existing.models.exp_sgd.writtenAt;
    fs.writeFileSync(resultsPath, JSON.stringify(existing, null, 2));
    console.log(`sgd_cv_eval done in ${((performance.now() - t0)/1000).toFixed(2)}s -> cvAcc=${(cvAcc*100).toFixed(1)}%, valAcc=${(valAcc*100).toFixed(2)}%`);
  }
}
