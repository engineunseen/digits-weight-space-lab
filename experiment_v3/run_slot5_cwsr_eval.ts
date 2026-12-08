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
} from '../src/lib/cnn64.ts';
import { upsample28To64 } from '../src/lib/preprocess64.ts';
import {
  applyDistortion64,
  generateAugmentedDigit64,
  generateOodSample64,
  mulberry32,
} from '../experiment_v2/distortions64.ts';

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
): Float32Array {
  const sc = createForwardScratch(w.c1Channels, w.c2Channels, w.c3Channels);
  const H = new Float32Array(count * w.hiddenDim);
  const tmpH = new Float32Array(w.hiddenDim);
  for (let i = 0; i < count; i++) {
    forwardCnnBackbone(x64, i * 4096, w, sc, tmpH);
    H.set(tmpH, i * w.hiddenDim);
  }
  return H;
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

function countChangedHeadWeights(baseW: DecodedCnnWeights, w: DecodedCnnWeights): number {
  let cnt = 0;
  for (let i = 0; i < w.headW.length; i++) {
    if (Math.abs(w.headW[i] - baseW.headW[i]) > 1e-6) cnt++;
  }
  return cnt;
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

async function main() {
  const tStart = performance.now();
  const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
  const rawDir = path.join(root, 'data', 'raw');
  const weightsDir = path.join(root, 'public', 'weights');

  console.log('=== SLOT 5: CLOSED-FORM CWSR WEIGHT REPAIR (0 SGD, ZERO R_TEST LEAKAGE) ===');
  const basePayload = JSON.parse(
    fs.readFileSync(path.join(weightsDir, 'v3_reference_cnn.json'), 'utf-8')
  ) as CnnWeightsPayload;
  const baseW = decodeCnnWeightsPayload(basePayload);

  const repairPathPrimary = path.join(root, 'data', 'repair_set_R.json');
  const repairPathFallback = path.join(root, 'public', 'assets', 'aistudio', 'atdigit_R_130samples_2026-11-22_5fe2ba22.json');
  const repairPath = fs.existsSync(repairPathPrimary) ? repairPathPrimary : repairPathFallback;
  const rawR = JSON.parse(fs.readFileSync(repairPath, 'utf-8')) as RepairSetFile;
  const { rTrain, rTest } = splitRepairSetR(rawR);
  console.log(`Loaded ${path.relative(root, repairPath)} (${rawR.samples.length}): R_train=${rTrain.length}, R_test=${rTest.length}`);

  const rTrainArr = samplesToArrays(rTrain);
  const rTestArr = samplesToArrays(rTest);
  const rTrainH = extractBackboneCache(baseW, rTrainArr.X, rTrain.length);
  const rTestH = extractBackboneCache(baseW, rTestArr.X, rTest.length);
  const rTestBaseEv = evaluateHead(baseW.headW, baseW.headb, 96, 11, rTestH, rTestArr.Y, rTest.length, undefined, true);

  // Load MNIST train/val for nominal replay covariance & val5k CV gating (ZERO R_test access!)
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
  const valCleanH = extractBackboneCache(baseW, valCleanX, 5000);
  const valCleanBaseAcc = evaluateHead(baseW.headW, baseW.headb, 96, 11, valCleanH, valCleanY, 5000).accuracy;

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
  const replayH = extractBackboneCache(baseW, replayX, replayTotal);

  console.log('Tuning CWSR via 2-fold CV inside R_train + val5k (0 SGD, 0 R_test access)...');
  const cvFoldA = rTrain.filter((s) => (s.variant === 1 && s.slotId !== 'b2-ood-1') || s.slotId === 'b1-ood-1' || s.block === 'manual');
  const cvFoldB = rTrain.filter((s) => s.variant === 2 || s.slotId === 'b2-ood-1');
  const cvArrA = samplesToArrays(cvFoldA);
  const cvArrB = samplesToArrays(cvFoldB);
  const cvCacheA = extractBackboneCache(baseW, cvArrA.X, cvFoldA.length);
  const cvCacheB = extractBackboneCache(baseW, cvArrB.X, cvFoldB.length);

  let bestCwsrCfg = { ratio: 0.85, gamma: 50, boost: 4.0, score: -Infinity, cvAcc: 0, valAcc: 0 };
  for (const ratio of [0.70, 0.80, 0.85, 0.90, 0.95]) {
    for (const gamma of [5, 15, 50, 150, 400]) {
      for (const boost of [2.0, 4.0, 6.0]) {
        const pA = applyCwsrCnnPatch({
          headW0: baseW.headW, headb0: baseW.headb, hiddenDim: 96, numClasses: 11,
          H_nom: replayH, nNom: replayTotal,
          H_rep: cvCacheA, y_rep: cvArrA.Y, nRep: cvFoldA.length,
          nullKeepVarianceRatio: ratio, gamma, targetBoost: boost,
        });
        const evB = evaluateHead(pA.headW_new, pA.headb_new, 96, 11, cvCacheB, cvArrB.Y, cvFoldB.length);
        const pB = applyCwsrCnnPatch({
          headW0: baseW.headW, headb0: baseW.headb, hiddenDim: 96, numClasses: 11,
          H_nom: replayH, nNom: replayTotal,
          H_rep: cvCacheB, y_rep: cvArrB.Y, nRep: cvFoldB.length,
          nullKeepVarianceRatio: ratio, gamma, targetBoost: boost,
        });
        const evA = evaluateHead(pB.headW_new, pB.headb_new, 96, 11, cvCacheA, cvArrA.Y, cvFoldA.length);
        const valA = evaluateHead(pA.headW_new, pA.headb_new, 96, 11, valCleanH, valCleanY, 5000);
        const valB = evaluateHead(pB.headW_new, pB.headb_new, 96, 11, valCleanH, valCleanY, 5000);
        const cvAcc = (evA.correct + evB.correct) / (evA.n + evB.n);
        const valAcc = 0.5 * (valA.accuracy + valB.accuracy);
        const minClean = valCleanBaseAcc - 0.02;
        const score = valAcc >= minClean ? cvAcc + 0.5 * valAcc : cvAcc - 4.0 * (minClean - valAcc);
        if (score > bestCwsrCfg.score) bestCwsrCfg = { ratio, gamma, boost, score, cvAcc, valAcc };
      }
    }
  }
  console.log(`  CWSR CV best: ${JSON.stringify(bestCwsrCfg)}`);

  const tSolve0 = performance.now();
  const cwsrFinal = applyCwsrCnnPatch({
    headW0: baseW.headW, headb0: baseW.headb, hiddenDim: 96, numClasses: 11,
    H_nom: replayH, nNom: replayTotal,
    H_rep: rTrainH, y_rep: rTrainArr.Y, nRep: rTrain.length,
    nullKeepVarianceRatio: bestCwsrCfg.ratio,
    gamma: bestCwsrCfg.gamma,
    targetBoost: bestCwsrCfg.boost,
  });
  const solveTimeSec = Number(((performance.now() - tSolve0) / 1000).toFixed(3));

  const cwsrW = cloneCnnWeights(baseW, 'exp_cwsr');
  cwsrW.headW = cwsrFinal.headW_new;
  cwsrW.headb = cwsrFinal.headb_new;
  const cwsrBytes = JSON.stringify(encodeCnnWeightsPayload(cwsrW));
  const cwsrPath = path.join(weightsDir, 'v3_r_cwsr.json');
  fs.writeFileSync(cwsrPath, cwsrBytes);
  const cwsrSha256 = crypto.createHash('sha256').update(cwsrBytes).digest('hex');
  const cwsrWrittenAt = new Date().toISOString();

  // Official held-out evaluation
  const testCleanX = new Float32Array(10000 * 4096);
  for (let i = 0; i < 10000; i++) upsample28To64(testClean28, i * 784, testCleanX, i * 4096);
  const buildDistortedSet = (srcX: Float32Array, count: number, family: 'narrow' | 'squashed' | 'rot45' | 'thick') => {
    const out = new Float32Array(count * 4096);
    for (let i = 0; i < count; i++) applyDistortion64(srcX, i * 4096, family, out, i * 4096);
    return out;
  };
  const testCleanH = extractBackboneCache(baseW, testCleanX, 10000);
  const narrowH = extractBackboneCache(baseW, buildDistortedSet(testCleanX, 10000, 'narrow'), 10000);
  const squashedH = extractBackboneCache(baseW, buildDistortedSet(testCleanX, 10000, 'squashed'), 10000);
  const rot45H = extractBackboneCache(baseW, buildDistortedSet(testCleanX, 10000, 'rot45'), 10000);
  const thickH = extractBackboneCache(baseW, buildDistortedSet(testCleanX, 10000, 'thick'), 10000);

  const rngOodTest = mulberry32(99911);
  const oodNoiseX = new Float32Array(1000 * 4096);
  const oodScribbleX = new Float32Array(1000 * 4096);
  const oodBlindScribbleX = new Float32Array(1000 * 4096);
  for (let i = 0; i < 1000; i++) {
    generateOodSample64('noise', rngOodTest, oodNoiseX, i * 4096);
    generateOodSample64('scribble', rngOodTest, oodScribbleX, i * 4096);
    generateOodSample64('blind_scribble', rngOodTest, oodBlindScribbleX, i * 4096);
  }
  const oodBlindH = extractBackboneCache(baseW, oodBlindScribbleX, 1000);
  const oodNoiseH = extractBackboneCache(baseW, oodNoiseX, 1000);

  const testCleanBaseEv = evaluateHead(baseW.headW, baseW.headb, 96, 11, testCleanH, testCleanY, 10000, undefined, true);

  const rTrainEv = evaluateHead(cwsrW.headW, cwsrW.headb, 96, 11, rTrainH, rTrainArr.Y, rTrain.length);
  const rTestEv = evaluateHead(cwsrW.headW, cwsrW.headb, 96, 11, rTestH, rTestArr.Y, rTest.length, rTestBaseEv.mask, false);
  const cleanEv = evaluateHead(cwsrW.headW, cwsrW.headb, 96, 11, testCleanH, testCleanY, 10000, testCleanBaseEv.mask, false);
  const narrowEv = evaluateHead(cwsrW.headW, cwsrW.headb, 96, 11, narrowH, testCleanY, 10000);
  const squashedEv = evaluateHead(cwsrW.headW, cwsrW.headb, 96, 11, squashedH, testCleanY, 10000);
  const rot45Ev = evaluateHead(cwsrW.headW, cwsrW.headb, 96, 11, rot45H, testCleanY, 10000);
  const thickEv = evaluateHead(cwsrW.headW, cwsrW.headb, 96, 11, thickH, testCleanY, 10000);
  const blindOod = scoreTop1OodFromH(cwsrW.headW, cwsrW.headb, 96, 11, oodBlindH, 1000);
  const noiseOod = scoreTop1OodFromH(cwsrW.headW, cwsrW.headb, 96, 11, oodNoiseH, 1000);
  const perBlock = evaluatePerBlock(rTest, rTestEv.preds);
  const changedWeights = countChangedHeadWeights(baseW, cwsrW);

  const { mask: _m1, preds: _p1, ...rTestStripped } = rTestEv;
  const { mask: _m2, preds: _p2, ...cleanStripped } = cleanEv;

  const resultsPath = path.join(root, 'experiment_v3', 'repair_r_results.json');
  const existing = JSON.parse(fs.readFileSync(resultsPath, 'utf-8'));

  existing.stageStatus = 'STAGE_A_COMPLETE_STAGE_B_PENDING';
  existing.generatedAt = cwsrWrittenAt;
  existing.tuning.cwsr = {
    ratio: bestCwsrCfg.ratio,
    gamma: bestCwsrCfg.gamma,
    boost: bestCwsrCfg.boost,
    score: bestCwsrCfg.score,
    cvAcc: bestCwsrCfg.cvAcc,
    valAcc: bestCwsrCfg.valAcc,
    rPrin: cwsrFinal.rPrin,
    tailCount: cwsrFinal.tailCount,
    solveTimeMs: cwsrFinal.timeMs,
  };
  existing.tuning.sgd = null;
  existing.tuning.growth = null;

  // Preserve Slots 1, 2, 3, 4 COMPLETELY untouched; add Slot 5 (exp_cwsr); keep Slots 6 & 7 absent
  existing.models = {
    baseline: existing.models.baseline,
    exp_llm_direct: existing.models.exp_llm_direct,
    exp_llm_interactive: existing.models.exp_llm_interactive,
    exp_llm_interactive_plus: existing.models.exp_llm_interactive_plus,
    exp_cwsr: {
      id: 'exp_cwsr',
      slotOrder: 5,
      weightsFile: '/weights/v3_r_cwsr.json',
      weightsSha256: cwsrSha256,
      writtenAt: cwsrWrittenAt,
      hiddenDim: 96,
      changedWeights,
      timeSec: solveTimeSec,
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
  const totalWall = ((performance.now() - tStart) / 1000).toFixed(2);

  console.log('\n[Slot 5 CWSR OFFICIAL HELD-OUT RESULTS] (wall=' + totalWall + 's):');
  console.log(
    `  5. exp_cwsr | dW=${changedWeights} rPrin=${cwsrFinal.rPrin}/96 tail=${cwsrFinal.tailCount}/${rTrain.length} | ` +
      `R_train=${rTrainEv.correct}/${rTrainEv.n} (${(rTrainEv.accuracy * 100).toFixed(1)}%) | ` +
      `R_test=${rTestEv.correct}/${rTestEv.n} (${(rTestEv.accuracy * 100).toFixed(1)}%, +${rTestEv.flipsFixed}/-${rTestEv.flipsBroken}, p=${rTestEv.mcnemarP?.toExponential(2)}) | ` +
      `b1=${(perBlock.b1.accuracy * 100).toFixed(0)}% b2=${(perBlock.b2.accuracy * 100).toFixed(0)}% b3=${(perBlock.b3.accuracy * 100).toFixed(0)}% b4=${(perBlock.b4.accuracy * 100).toFixed(0)}% | ` +
      `MNIST=${(cleanEv.accuracy * 100).toFixed(2)}% narrow=${(narrowEv.accuracy * 100).toFixed(1)}% squashed=${(squashedEv.accuracy * 100).toFixed(1)}% rot45=${(rot45Ev.accuracy * 100).toFixed(1)}% thick=${(thickEv.accuracy * 100).toFixed(1)}% | ` +
      `blindOOD=${(blindOod * 100).toFixed(1)}% noiseOOD=${(noiseOod * 100).toFixed(1)}%`
  );
  console.log(`Saved ${cwsrPath} (sha256=${cwsrSha256.slice(0, 12)}...) and updated repair_r_results.json.`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
