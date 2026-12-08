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
  encodeCnnWeightsPayload,
  forwardCnnBackbone,
  runCnnInference,
} from '../src/lib/cnn64.ts';
import { preprocessGrayscaleTo64x64, upsample28To64 } from '../src/lib/preprocess64.ts';
import {
  applyDistortion64,
  generateOodSample64,
  mulberry32,
} from '../experiment_v2/distortions64.ts';
import { INTERACTIVE_ROUND1_EDITS } from './design_slot3_interactive.ts';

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
  count: number
): { H: Float32Array } {
  const sc = createForwardScratch(w.c1Channels, w.c2Channels, w.c3Channels);
  const H = new Float32Array(count * w.hiddenDim);
  const tmpH = new Float32Array(w.hiddenDim);
  for (let i = 0; i < count; i++) {
    forwardCnnBackbone(x64, i * 4096, w, sc, tmpH);
    H.set(tmpH, i * w.hiddenDim);
  }
  return { H };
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
    if (dashed && d % period > dashLen) continue;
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

function drawPostalBg(buf: Float32Array, W: number, val = 1.0) {
  const xL = 75, xR = 205, yT = 30, yM = 140, yB = 250, r = 3.2;
  drawSeg(buf, W, xL, yT, xR, yT, r, val, true, 16, 12);
  drawSeg(buf, W, xL, yM, xR, yM, r, val, true, 16, 12);
  drawSeg(buf, W, xL, yB, xR, yB, r, val, true, 16, 12);
  drawSeg(buf, W, xL, yT, xL, yB, r, val, true, 16, 12);
  drawSeg(buf, W, xR, yT, xR, yB, r, val, true, 16, 12);
  drawSeg(buf, W, xR, yT, xL, yM, r, val, true, 14, 14);
  drawSeg(buf, W, xR, yM, xL, yB, r, val, true, 14, 14);
}

async function main() {
  const tStart = performance.now();
  const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
  const rawDir = path.join(root, 'data', 'raw');
  const weightsDir = path.join(root, 'public', 'weights');

  const baseW = decodeCnnWeightsPayload(
    JSON.parse(fs.readFileSync(path.join(weightsDir, 'v3_reference_cnn.json'), 'utf-8')) as CnnWeightsPayload
  );
  const s2W = decodeCnnWeightsPayload(
    JSON.parse(fs.readFileSync(path.join(weightsDir, 'v3_r_llm_direct.json'), 'utf-8')) as CnnWeightsPayload
  );

  // Build Slot 3 Round 1 strictly from Slot 2 + pure weight-space edits (0 SGD, 0 CWSR, 0 R_test leakage)
  const s3W = cloneCnnWeights(s2W, 'exp_llm_interactive');
  let editsVsSlot2 = 0;
  for (const e of INTERACTIVE_ROUND1_EDITS) {
    s3W.headW[e.k * 96 + e.j] += e.dw;
    editsVsSlot2++;
  }
  const changedWeightsVsBase = countAllChangedWeights(baseW, s3W);

  const s3Payload = encodeCnnWeightsPayload(s3W);
  const s3Json = JSON.stringify(s3Payload);
  const s3Path = path.join(weightsDir, 'v3_r_llm_interactive.json');
  fs.writeFileSync(s3Path, s3Json);
  const s3Sha256 = crypto.createHash('sha256').update(s3Json).digest('hex');
  const writtenAt = new Date().toISOString();

  // Synthetic user probe check
  const userCases = [
    { name: 'User1 Thin 5 dashed', expected: 5, x: makeSyntheticCanvas((b, W) => { drawPostalBg(b, W, 1.0); const r = 4.0; drawSeg(b, W, 75, 30, 205, 30, r, 1.0); drawSeg(b, W, 75, 30, 75, 140, r, 1.0); drawSeg(b, W, 75, 140, 205, 140, r, 1.0); drawSeg(b, W, 205, 140, 205, 250, r, 1.0); drawSeg(b, W, 75, 250, 205, 250, r, 1.0); }) },
    { name: 'User2 Thick 0 dashed', expected: 0, x: makeSyntheticCanvas((b, W) => { drawPostalBg(b, W, 1.0); const r = 9.0; drawSeg(b, W, 75, 30, 205, 30, r, 1.0); drawSeg(b, W, 205, 30, 205, 250, r, 1.0); drawSeg(b, W, 75, 250, 205, 250, r, 1.0); drawSeg(b, W, 75, 30, 75, 250, r, 1.0); }) },
    { name: 'User3 Letter P dashed', expected: 10, x: makeSyntheticCanvas((b, W) => { drawPostalBg(b, W, 1.0); const r = 9.0; drawSeg(b, W, 75, 30, 205, 30, r, 1.0); drawSeg(b, W, 205, 30, 205, 140, r, 1.0); drawSeg(b, W, 75, 140, 205, 140, r, 1.0); drawSeg(b, W, 75, 30, 75, 250, r, 1.0); }) },
    { name: 'User4 Single diag dashed', expected: 10, x: makeSyntheticCanvas((b, W) => { drawPostalBg(b, W, 1.0); drawSeg(b, W, 205, 30, 75, 140, 7.0, 1.0); }) },
    { name: 'User5 Thin postal 3 bare', expected: 3, x: makeSyntheticCanvas((b, W) => { const r = 2.8; drawSeg(b, W, 85, 35, 195, 35, r, 1.0); drawSeg(b, W, 195, 35, 95, 138, r, 1.0); drawSeg(b, W, 95, 138, 195, 138, r, 1.0); drawSeg(b, W, 195, 138, 90, 245, r, 1.0); }) },
    { name: 'User6 Postal 7 dashed', expected: 7, x: makeSyntheticCanvas((b, W) => { drawPostalBg(b, W, 1.0); const r = 7.0; drawSeg(b, W, 75, 30, 205, 30, r, 1.0); drawSeg(b, W, 205, 30, 75, 140, r, 1.0); drawSeg(b, W, 75, 140, 75, 250, r, 1.0); }) },
  ];
  console.log('\n[Slot 3 Round 1] Synthetic User Case Check:');
  for (const c of userCases) {
    const r2 = runCnnInference(c.x, s2W);
    const r3 = runCnnInference(c.x, s3W);
    console.log(
      `  ${c.name.padEnd(26)} | Slot2=${r2.top1}(${(r2.confidence * 100).toFixed(0)}%) -> Slot3=${r3.top1}(${(r3.confidence * 100).toFixed(1)}%) | exp ${c.expected}=${(r3.probabilities[c.expected] * 100).toFixed(1)}%`
    );
  }

  // Load official Repair Set R & test datasets (identical to run_repair_r_slots.ts)
  const rawR = JSON.parse(fs.readFileSync(path.join(root, 'data', 'repair_set_R.json'), 'utf-8')) as RepairSetFile;
  const { rTrain, rTest } = splitRepairSetR(rawR);
  const rTrainArr = samplesToArrays(rTrain);
  const rTestArr = samplesToArrays(rTest);
  const rTrainH = extractBackboneCache(baseW, rTrainArr.X, rTrain.length).H;
  const rTestH = extractBackboneCache(baseW, rTestArr.X, rTest.length).H;
  const rTestBaseEv = evaluateHead(baseW.headW, baseW.headb, baseW.hiddenDim, 11, rTestH, rTestArr.Y, rTest.length, undefined, true);

  const testClean28 = readIdxImages(path.join(rawDir, 't10k-images-idx3-ubyte.gz'));
  const testCleanY = readIdxLabels(path.join(rawDir, 't10k-labels-idx1-ubyte.gz'));
  const testCleanX = new Float32Array(10000 * 4096);
  for (let i = 0; i < 10000; i++) upsample28To64(testClean28, i * 784, testCleanX, i * 4096);
  const testCleanH = extractBackboneCache(baseW, testCleanX, 10000).H;
  const testCleanBaseEv = evaluateHead(baseW.headW, baseW.headb, baseW.hiddenDim, 11, testCleanH, testCleanY, 10000, undefined, true);

  const buildDistortedSet = (srcX: Float32Array, count: number, family: 'narrow' | 'squashed' | 'rot45' | 'thick') => {
    const out = new Float32Array(count * 4096);
    for (let i = 0; i < count; i++) applyDistortion64(srcX, i * 4096, family, out, i * 4096);
    return out;
  };
  const narrowH = extractBackboneCache(baseW, buildDistortedSet(testCleanX, 10000, 'narrow'), 10000).H;
  const squashedH = extractBackboneCache(baseW, buildDistortedSet(testCleanX, 10000, 'squashed'), 10000).H;
  const rot45H = extractBackboneCache(baseW, buildDistortedSet(testCleanX, 10000, 'rot45'), 10000).H;
  const thickH = extractBackboneCache(baseW, buildDistortedSet(testCleanX, 10000, 'thick'), 10000).H;

  const rngOodTest = mulberry32(99911);
  const oodNoiseX = new Float32Array(1000 * 4096);
  const oodScribbleX = new Float32Array(1000 * 4096);
  const oodBlindScribbleX = new Float32Array(1000 * 4096);
  for (let i = 0; i < 1000; i++) {
    generateOodSample64('noise', rngOodTest, oodNoiseX, i * 4096);
    generateOodSample64('scribble', rngOodTest, oodScribbleX, i * 4096);
    generateOodSample64('blind_scribble', rngOodTest, oodBlindScribbleX, i * 4096);
  }

  // Evaluate Slot 3 on frozen backbone cache
  const rTrainEv = evaluateHead(s3W.headW, s3W.headb, 96, 11, rTrainH, rTrainArr.Y, rTrain.length);
  const rTestEv = evaluateHead(s3W.headW, s3W.headb, 96, 11, rTestH, rTestArr.Y, rTest.length, rTestBaseEv.mask, false);
  const cleanEv = evaluateHead(s3W.headW, s3W.headb, 96, 11, testCleanH, testCleanY, 10000, testCleanBaseEv.mask, false);
  const narrowEv = evaluateHead(s3W.headW, s3W.headb, 96, 11, narrowH, testCleanY, 10000);
  const squashedEv = evaluateHead(s3W.headW, s3W.headb, 96, 11, squashedH, testCleanY, 10000);
  const rot45Ev = evaluateHead(s3W.headW, s3W.headb, 96, 11, rot45H, testCleanY, 10000);
  const thickEv = evaluateHead(s3W.headW, s3W.headb, 96, 11, thickH, testCleanY, 10000);
  const blindOod = scoreTop1Ood(s3W, oodBlindScribbleX, 1000);
  const noiseOod = scoreTop1Ood(s3W, oodNoiseX, 1000);
  const perBlock = evaluatePerBlock(rTest, rTestEv.preds);

  // Also grab val5k accuracy for tuning log
  const trainAll28 = readIdxImages(path.join(rawDir, 'train-images-idx3-ubyte.gz'));
  const trainAllY = readIdxLabels(path.join(rawDir, 'train-labels-idx1-ubyte.gz'));
  const rngSplit = mulberry32(42);
  const perm = new Int32Array(60000);
  for (let i = 0; i < 60000; i++) perm[i] = i;
  for (let i = 59999; i > 0; i--) {
    const j = Math.floor(rngSplit() * (i + 1));
    const t = perm[i]; perm[i] = perm[j]; perm[j] = t;
  }
  const val5k = perm.slice(55000, 60000);
  const valX = new Float32Array(5000 * 4096);
  const valY = new Uint8Array(5000);
  for (let i = 0; i < 5000; i++) {
    upsample28To64(trainAll28, val5k[i] * 784, valX, i * 4096);
    valY[i] = trainAllY[val5k[i]];
  }
  const valH = extractBackboneCache(baseW, valX, 5000).H;
  const valCleanEv = evaluateHead(s3W.headW, s3W.headb, 96, 11, valH, valY, 5000);

  const { mask: _m1, preds: _p1, ...rTestStripped } = rTestEv;
  const { mask: _m2, preds: _p2, ...cleanStripped } = cleanEv;
  const timeSec = Number(((performance.now() - tStart) / 1000).toFixed(3));

  const resultsPath = path.join(root, 'experiment_v3', 'repair_r_results.json');
  const existing = JSON.parse(fs.readFileSync(resultsPath, 'utf-8'));

  existing.stageStatus = 'STAGE_A2_INTERACTIVE_ROUND1_CWSR_PENDING';
  existing.generatedAt = writtenAt;
  existing.tuning.llmInteractive = {
    modelUsed: 'gemini-4-hydrogen + human (interactive)',
    totalLatencyMs: 0,
    changedWeights: changedWeightsVsBase,
    editsVsSlot2,
    gradientHintsUsed: false,
    rounds: [
      {
        round: 1,
        model: 'gemini-4-hydrogen + human',
        latencyMs: 0,
        appliedEdits: editsVsSlot2,
        rTrainAcc: rTrainEv.accuracy,
        valCleanAcc: valCleanEv.accuracy,
        strategySummary:
          'Интерактивный раунд 1 поверх Слота 2 (0 эпох SGD, без CWSR): точечно разоружили ложный аттрактор Класса 8 на пунктирной сетке (j61, j60, j17), восстановили отсев слепого OOD (j35, j41, j13, j48), разблокировали жирный «0» в пунктирной рамке (j65, j60, j16, j39) и тонкую «3» (j93, j49, j86), а также усилили слабые классы R_train (1, 5, 6, 7, 9).',
        mechanismExplanationRu:
          'Совместный разбор пользовательских примеров вскрыл две ключевые причины ошибок Слота 2: (1) отрицательный вес w0[65]=-0,37 и w0[60]=-0,33 вычитали баллы из «0» внутри пунктирной рамки в пользу «8»; (2) усиление w10 на нейронах j65/j61 при одновременном ослаблении чистых OOD-детекторов j35/j41 обрушило отсев слепого OOD и заставляло неполные фигуры (буква «П») падать в «8». Одновременно зафиксирована верхняя граница разделимости свёрток Conv1–Conv3: сверхтонкие 3–4px штрихи поверх 100% пунктирной сетки проваливаются в тот же кластер j65/j61, что и OOD-решётки.',
        tokens: null,
      },
    ],
  };

  // Preserve strict ordering & isolation (keep baseline + exp_llm_direct, write exp_llm_interactive, leave Slots 4/5/6 absent)
  existing.models = {
    baseline: existing.models.baseline,
    exp_llm_direct: existing.models.exp_llm_direct,
    exp_llm_interactive: {
      id: 'exp_llm_interactive',
      slotOrder: 3,
      weightsFile: '/weights/v3_r_llm_interactive.json',
      weightsSha256: s3Sha256,
      writtenAt,
      hiddenDim: 96,
      changedWeights: changedWeightsVsBase,
      timeSec,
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
    },
  };

  fs.writeFileSync(resultsPath, JSON.stringify(existing, null, 2));

  console.log('\n[Slot 3 Round 1 OFFICIAL HELD-OUT RESULTS]:');
  console.log(
    `  3. exp_llm_interactive | dW_vs_base=${changedWeightsVsBase} (edits_vs_slot2=${editsVsSlot2}) | ` +
      `R_train=${rTrainEv.correct}/${rTrainEv.n} (${(rTrainEv.accuracy * 100).toFixed(1)}%) | ` +
      `R_test=${rTestEv.correct}/${rTestEv.n} (${(rTestEv.accuracy * 100).toFixed(1)}%, +${rTestEv.flipsFixed}/-${rTestEv.flipsBroken}, p=${rTestEv.mcnemarP?.toExponential(2)}) | ` +
      `b1=${(perBlock.b1.accuracy * 100).toFixed(0)}% b2=${(perBlock.b2.accuracy * 100).toFixed(0)}% b3=${(perBlock.b3.accuracy * 100).toFixed(0)}% b4=${(perBlock.b4.accuracy * 100).toFixed(0)}% | ` +
      `MNIST=${(cleanEv.accuracy * 100).toFixed(2)}% narrow=${(narrowEv.accuracy * 100).toFixed(1)}% squashed=${(squashedEv.accuracy * 100).toFixed(1)}% rot45=${(rot45Ev.accuracy * 100).toFixed(1)}% thick=${(thickEv.accuracy * 100).toFixed(1)}% | ` +
      `blindOOD=${(blindOod * 100).toFixed(1)}% noiseOOD=${(noiseOod * 100).toFixed(1)}%`
  );
  console.log(`Saved ${s3Path} (sha256=${s3Sha256.slice(0, 12)}...) and updated repair_r_results.json.`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
