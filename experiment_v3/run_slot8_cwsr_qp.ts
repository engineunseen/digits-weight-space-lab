/**
 * Slot 8 — Asymmetric OOD-Constrained CWSR-QP (Eq. 2).
 *
 * Strictly zero-leakage deterministic convex solver inside the nominal null-space P_perp:
 *   1. Computes nominal covariance Sigma_nom on replayH (1500 digits + 350 replay OOD)
 *      and orthogonal projector P_perp = I - U_prin U_prin^T.
 *   2. Automatically builds anisotropic OOD-protection diagonal matrix Gamma_OOD from
 *      replay OOD vs. digit activation ratios (ZERO hardcoding of j15/j75/j87!).
 *   3. Solves the strictly convex objective inside P_perp (Eq. 2) via deterministic
 *      Nesterov Accelerated Projected Gradient (0 SGD, 0 randomness, 0 LLM):
 *        min_{dW U_prin = 0}  L_tail(W0 + dW; R_train)
 *                           + 0.5 * || dW * Gamma_OOD^(1/2) ||_F^2
 *                           + lambda_ood * sCVaR_alpha(OOD margin violations on replayOOD)
 *                           + lambda_nom * L_nom(W0 + dW; replayDigits)
 *   4. Tunes hyperparameters STRICTLY via 2-fold CV on R_train (82) + val5k + replayOOD
 *      (ZERO access to R_test, MNIST 10k, or Blind OOD 1k during tuning!).
 *   5. Does NOT modify any frozen Slot 1-7 weights, manifest.json, or results.json.
 *      Saves outputs exclusively to:
 *        - experiment_v3/v3_r_cwsr_qp.json
 *        - experiment_v3/slot8_cwsr_qp_results.json
 */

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

function extractBackboneCache(w: DecodedCnnWeights, x64: Float32Array, count: number): Float32Array {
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

function splitRepairSetR(raw: RepairSetFile) {
  const chron = [...raw.samples].sort((a, b) => a.createdAt.localeCompare(b.createdAt));
  let blkIdx = 1;
  const seen = new Set<number>();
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
      seen.clear();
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

function evaluatePerBlock(samples: TaggedRepairSample[], preds: Uint8Array) {
  const out: Record<string, { n: number; correct: number; accuracy: number }> = {
    b1: { n: 0, correct: 0, accuracy: 0 },
    b2: { n: 0, correct: 0, accuracy: 0 },
    b3: { n: 0, correct: 0, accuracy: 0 },
    b4: { n: 0, correct: 0, accuracy: 0 },
  };
  for (let i = 0; i < samples.length; i++) {
    const b = samples[i].block;
    if (!out[b]) continue;
    out[b].n++;
    if (preds[i] === samples[i].trueLabel) out[b].correct++;
  }
  for (const k of Object.keys(out)) {
    out[k].accuracy = out[k].n > 0 ? out[k].correct / out[k].n : 0;
  }
  return out;
}

function jacobiEigen(A_in: Float64Array, D: number) {
  const A = new Float64Array(A_in);
  const V = new Float64Array(D * D);
  for (let i = 0; i < D; i++) V[i * D + i] = 1;

  for (let sweep = 0; sweep < 45; sweep++) {
    let maxOff = 0;
    for (let p = 0; p < D - 1; p++) {
      for (let q = p + 1; q < D; q++) {
        const apq = A[p * D + q];
        const absApq = Math.abs(apq);
        if (absApq > maxOff) maxOff = absApq;
        if (absApq < 1e-11) continue;
        const app = A[p * D + p];
        const aqq = A[q * D + q];
        const tau = (aqq - app) / (2 * apq);
        const t = tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;
        A[p * D + p] = app - t * apq;
        A[q * D + q] = aqq + t * apq;
        A[p * D + q] = 0;
        A[q * D + p] = 0;
        for (let r = 0; r < D; r++) {
          if (r !== p && r !== q) {
            const arp = A[r * D + p];
            const arq = A[r * D + q];
            A[r * D + p] = c * arp - s * arq;
            A[p * D + r] = A[r * D + p];
            A[r * D + q] = s * arp + c * arq;
            A[q * D + r] = A[r * D + q];
          }
          const vrp = V[r * D + p];
          const vrq = V[r * D + q];
          V[r * D + p] = c * vrp - s * vrq;
          V[r * D + q] = s * vrp + c * vrq;
        }
      }
    }
    if (maxOff < 1e-10) break;
  }

  const order = Array.from({ length: D }, (_, i) => i).sort((a, b) => A[b * D + b] - A[a * D + a]);
  const vals = new Float64Array(D);
  const vecs = new Float64Array(D * D);
  for (let col = 0; col < D; col++) {
    const src = order[col];
    vals[col] = Math.max(0, A[src * D + src]);
    for (let r = 0; r < D; r++) vecs[r * D + col] = V[r * D + src];
  }
  return { vals, vecs };
}

/** Precompute nominal covariance eigenvectors & per-neuron OOD selectivity ratios strictly from replayH. */
function buildNullSpaceAndOodProfile(
  headW0: Float32Array,
  H_dig: Float32Array,
  nDig: number,
  H_ood: Float32Array,
  nOod: number,
  D: number
) {
  const nNom = nDig + nOod;
  const sigma = new Float64Array(D * D);
  const meanDig = new Float64Array(D);
  const meanOod = new Float64Array(D);

  for (let n = 0; n < nDig; n++) {
    const off = n * D;
    for (let i = 0; i < D; i++) {
      const hi = H_dig[off + i];
      if (hi === 0) continue;
      meanDig[i] += hi;
      for (let j = i; j < D; j++) sigma[i * D + j] += hi * H_dig[off + j];
    }
  }
  for (let n = 0; n < nOod; n++) {
    const off = n * D;
    for (let i = 0; i < D; i++) {
      const hi = H_ood[off + i];
      if (hi === 0) continue;
      meanOod[i] += hi;
      for (let j = i; j < D; j++) sigma[i * D + j] += hi * H_ood[off + j];
    }
  }
  for (let i = 0; i < D; i++) {
    meanDig[i] /= nDig;
    meanOod[i] /= nOod;
    for (let j = i; j < D; j++) {
      sigma[i * D + j] /= nNom;
      sigma[j * D + i] = sigma[i * D + j];
    }
  }

  const eig = jacobiEigen(sigma, D);
  const oodSelectivity = new Float64Array(D);
  for (let j = 0; j < D; j++) {
    const ratio = meanOod[j] / (meanDig[j] + 1e-3);
    const w10 = headW0[CNN_OOD_CLASS * D + j];
    // Pure OOD detector score: fires strongly on OOD relative to digits AND positively weighted into Class 10
    oodSelectivity[j] = ratio > 1.0 && w10 > 0 ? ratio - 1.0 : 0.0;
  }

  return { eig, oodSelectivity, meanDig, meanOod };
}

function buildPperp(eig: { vals: Float64Array; vecs: Float64Array }, D: number, ratio: number) {
  let totalVar = 0;
  for (let i = 0; i < D; i++) totalVar += eig.vals[i];
  let cumVar = 0;
  let rPrin = 0;
  for (let i = 0; i < D - 1; i++) {
    cumVar += eig.vals[i];
    rPrin = i + 1;
    if (cumVar / Math.max(1e-12, totalVar) >= ratio) break;
  }
  const Pperp = new Float64Array(D * D);
  for (let i = 0; i < D; i++) {
    for (let j = 0; j < D; j++) {
      let proj = 0;
      for (let r = 0; r < rPrin; r++) proj += eig.vecs[i * D + r] * eig.vecs[j * D + r];
      Pperp[i * D + j] = (i === j ? 1 : 0) - proj;
    }
  }
  return { Pperp, rPrin };
}

/**
 * Deterministic Convex Solver for Asymmetric OOD-Constrained CWSR-QP (Eq. 2).
 * Uses Nesterov Accelerated Projected Gradient inside null-space P_perp.
 * Zero SGD, zero randomness, exact convex optimum in ~50-150 ms.
 */
function solveCwsrQp(opts: {
  headW0: Float32Array;
  headb0: Float32Array;
  D: number;
  C: number;
  Pperp: Float64Array;
  oodSelectivity: Float64Array;
  H_rep: Float32Array;
  y_rep: Uint8Array;
  nRep: number;
  H_dig: Float32Array;
  y_dig: Uint8Array;
  nDig: number;
  H_ood: Float32Array;
  nOod: number;
  gammaBase: number;
  betaOod: number;
  lambdaOod: number;
  lambdaNom: number;
  cvarAlpha?: number;
  oodMargin?: number;
  maxIters?: number;
}) {
  const t0 = performance.now();
  const {
    headW0,
    headb0,
    D,
    C,
    Pperp,
    oodSelectivity,
    H_rep,
    y_rep,
    nRep,
    H_dig,
    y_dig,
    nDig,
    H_ood,
    nOod,
    gammaBase,
    betaOod,
    lambdaOod,
    lambdaNom,
  } = opts;

  const alpha = opts.cvarAlpha ?? 0.2;
  const oodMargin = opts.oodMargin ?? 1.25;
  const maxIters = opts.maxIters ?? 120;

  // Build anisotropic diagonal stiffness Gamma_OOD
  const gammaDiag = new Float64Array(D);
  for (let j = 0; j < D; j++) {
    const s = oodSelectivity[j];
    gammaDiag[j] = gammaBase * (1.0 + betaOod * s * s);
  }

  // Working variables: dW (current), Y_acc (Nesterov extrapolated), dW_prev
  const dW = new Float64Array(C * D);
  const Y_acc = new Float64Array(C * D);
  const dW_prev = new Float64Array(C * D);
  const grad = new Float64Array(C * D);
  const projGrad = new Float64Array(C * D);
  const logits = new Float64Array(C);
  const probs = new Float64Array(C);

  // Pre-allocate OOD violation buffer for sCVaR top-k tail
  const kTail = Math.max(1, Math.ceil(alpha * nOod));
  const oodViol = new Float64Array(nOod);
  const oodTopDigit = new Int32Array(nOod);
  const oodIdx = Array.from({ length: nOod }, (_, i) => i);

  // Estimate Lipschitz step size conservatively from empirical feature energy + max gamma
  let maxGamma = 0;
  for (let j = 0; j < D; j++) if (gammaDiag[j] > maxGamma) maxGamma = gammaDiag[j];
  let stepSize = 1.0 / Math.max(12.0, maxGamma * 1.4 + 28.0);

  const evalObjAndGrad = (Wdelta: Float64Array, G: Float64Array): number => {
    G.fill(0);
    let loss = 0;

    // 1. Repair Set R_train cross-entropy loss
    const invRep = 1.0 / nRep;
    for (let n = 0; n < nRep; n++) {
      const hOff = n * D;
      let maxL = -Infinity;
      for (let k = 0; k < C; k++) {
        let s = headb0[k];
        const row = k * D;
        for (let j = 0; j < D; j++) s += H_rep[hOff + j] * (headW0[row + j] + Wdelta[row + j]);
        logits[k] = s;
        if (s > maxL) maxL = s;
      }
      let sumExp = 0;
      for (let k = 0; k < C; k++) {
        const e = Math.exp(logits[k] - maxL);
        probs[k] = e;
        sumExp += e;
      }
      const label = y_rep[n];
      loss += invRep * (maxL + Math.log(sumExp) - logits[label]);
      for (let k = 0; k < C; k++) {
        const diff = (probs[k] / sumExp - (k === label ? 1.0 : 0.0)) * invRep;
        const row = k * D;
        for (let j = 0; j < D; j++) {
          const hj = H_rep[hOff + j];
          if (hj !== 0) G[row + j] += diff * hj;
        }
      }
    }

    // 2. Anisotropic OOD-protection quadratic regularizer: 0.5 * || dW * Gamma_OOD^(1/2) ||_F^2
    for (let k = 0; k < C; k++) {
      const row = k * D;
      for (let j = 0; j < D; j++) {
        const w = Wdelta[row + j];
        const g = gammaDiag[j];
        loss += 0.5 * g * w * w;
        G[row + j] += g * w;
      }
    }

    // 3. Explicit convex sCVaR_alpha OOD margin violation penalty on replayOOD
    if (lambdaOod > 0 && nOod > 0) {
      for (let m = 0; m < nOod; m++) {
        const hOff = m * D;
        let maxDig = -Infinity;
        let bestDig = 0;
        let l10 = headb0[CNN_OOD_CLASS];
        const row10 = CNN_OOD_CLASS * D;
        for (let j = 0; j < D; j++) l10 += H_ood[hOff + j] * (headW0[row10 + j] + Wdelta[row10 + j]);
        for (let k = 0; k < CNN_OOD_CLASS; k++) {
          let s = headb0[k];
          const row = k * D;
          for (let j = 0; j < D; j++) s += H_ood[hOff + j] * (headW0[row + j] + Wdelta[row + j]);
          if (s > maxDig) {
            maxDig = s;
            bestDig = k;
          }
        }
        const v = maxDig - l10 + oodMargin;
        oodViol[m] = v > 0 ? v : 0;
        oodTopDigit[m] = bestDig;
      }
      // Sort descending to take worst alpha-fraction (CVaR tail)
      oodIdx.sort((a, b) => oodViol[b] - oodViol[a]);
      const scaleOod = lambdaOod / kTail;
      for (let t = 0; t < kTail; t++) {
        const m = oodIdx[t];
        const v = oodViol[m];
        if (v <= 0) break;
        // Smooth quadratic hinge for C^1 convexity: 0.5 * v^2
        loss += 0.5 * scaleOod * v * v;
        const coeff = scaleOod * v;
        const hOff = m * D;
        const rowDig = oodTopDigit[m] * D;
        const row10 = CNN_OOD_CLASS * D;
        for (let j = 0; j < D; j++) {
          const hj = H_ood[hOff + j];
          if (hj !== 0) {
            G[rowDig + j] += coeff * hj;
            G[row10 + j] -= coeff * hj;
          }
        }
      }
    }

    // 4. Nominal digit anchor on replayDigits (light preservation of nominal decision margins)
    if (lambdaNom > 0 && nDig > 0) {
      const scaleNom = lambdaNom / nDig;
      for (let m = 0; m < nDig; m++) {
        const hOff = m * D;
        let maxL = -Infinity;
        for (let k = 0; k < C; k++) {
          let s = headb0[k];
          const row = k * D;
          for (let j = 0; j < D; j++) s += H_dig[hOff + j] * (headW0[row + j] + Wdelta[row + j]);
          logits[k] = s;
          if (s > maxL) maxL = s;
        }
        let sumExp = 0;
        for (let k = 0; k < C; k++) {
          const e = Math.exp(logits[k] - maxL);
          probs[k] = e;
          sumExp += e;
        }
        const label = y_dig[m];
        loss += scaleNom * (maxL + Math.log(sumExp) - logits[label]);
        for (let k = 0; k < C; k++) {
          const diff = (probs[k] / sumExp - (k === label ? 1.0 : 0.0)) * scaleNom;
          const row = k * D;
          for (let j = 0; j < D; j++) {
            const hj = H_dig[hOff + j];
            if (hj !== 0) G[row + j] += diff * hj;
          }
        }
      }
    }

    return loss;
  };

  // Project a C x D matrix onto null-space P_perp on the right: M <- M * P_perp
  const projectRightPperp = (src: Float64Array, dst: Float64Array) => {
    for (let k = 0; k < C; k++) {
      const row = k * D;
      for (let j = 0; j < D; j++) {
        let s = 0;
        for (let r = 0; r < D; r++) s += src[row + r] * Pperp[r * D + j];
        dst[row + j] = s;
      }
    }
  };

  let prevLoss = Infinity;
  let tNest = 1.0;
  for (let it = 0; it < maxIters; it++) {
    const loss = evalObjAndGrad(Y_acc, grad);
    projectRightPperp(grad, projGrad);

    // Backtracking safety if loss spikes
    if (loss > prevLoss * 1.25 && it > 2) {
      stepSize *= 0.5;
      Y_acc.set(dW);
      tNest = 1.0;
      continue;
    }
    prevLoss = loss;

    dW_prev.set(dW);
    let maxStep = 0;
    for (let i = 0; i < C * D; i++) {
      const upd = stepSize * projGrad[i];
      if (Math.abs(upd) > maxStep) maxStep = Math.abs(upd);
      dW[i] = Y_acc[i] - upd;
    }

    const tNext = 0.5 * (1.0 + Math.sqrt(1.0 + 4.0 * tNest * tNest));
    const beta = (tNest - 1.0) / tNext;
    for (let i = 0; i < C * D; i++) {
      Y_acc[i] = dW[i] + beta * (dW[i] - dW_prev[i]);
    }
    tNest = tNext;

    if (maxStep < 1e-5) break;
  }

  // Final exact projection onto P_perp to guarantee dW * U_prin = 0 to machine precision
  projectRightPperp(dW, Y_acc);
  dW.set(Y_acc);

  const headW_new = new Float32Array(headW0);
  let changedWeights = 0;
  for (let i = 0; i < C * D; i++) {
    headW_new[i] += dW[i];
    if (Math.abs(dW[i]) > 1e-4) changedWeights++;
  }

  return {
    headW_new,
    headb_new: new Float32Array(headb0),
    changedWeights,
    timeMs: Number((performance.now() - t0).toFixed(2)),
  };
}

async function main() {
  const tStart = performance.now();
  const root = path.resolve(import.meta.dirname, '..');
  const rawDir = path.join(root, 'data', 'raw');
  const weightsDir = path.join(root, 'public', 'weights');

  console.log('=== SLOT 8: ASYMMETRIC OOD-CONSTRAINED CWSR-QP (EQ. 2, ZERO R_TEST LEAKAGE) ===');
  const basePayload = JSON.parse(
    fs.readFileSync(path.join(weightsDir, 'v3_reference_cnn.json'), 'utf-8')
  ) as CnnWeightsPayload;
  const baseW = decodeCnnWeightsPayload(basePayload);

  const rawR = JSON.parse(fs.readFileSync(path.join(root, 'data', 'repair_set_R.json'), 'utf-8')) as RepairSetFile;
  const { rTrain, rTest } = splitRepairSetR(rawR);
  const rTrainArr = samplesToArrays(rTrain);
  const rTestArr = samplesToArrays(rTest);
  const rTrainH = extractBackboneCache(baseW, rTrainArr.X, rTrain.length);
  const rTestH = extractBackboneCache(baseW, rTestArr.X, rTest.length);
  const rTestBaseEv = evaluateHead(baseW.headW, baseW.headb, 96, 11, rTestH, rTestArr.Y, rTest.length, undefined, true);

  // Load MNIST train/val & replay (EXACT same split & seeds as Slot 5 CWSR!)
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
  const replayDigX = new Float32Array(REPLAY_DIGITS * 4096);
  const replayDigY = new Uint8Array(REPLAY_DIGITS);
  const scratchA = new Float32Array(4096);
  const scratchB = new Float32Array(4096);
  for (let i = 0; i < REPLAY_DIGITS; i++) {
    const idx = train55k[rOrder[i]];
    if (i < 600) {
      upsample28To64(trainAll28, idx * 784, replayDigX, i * 4096);
    } else {
      generateAugmentedDigit64(trainAll28, idx, trainAllY[idx], rngReplay, replayDigX, i * 4096, scratchA, scratchB);
    }
    replayDigY[i] = trainAllY[idx];
  }
  const replayOodX = new Float32Array(REPLAY_OOD * 4096);
  const rngReplayOod = mulberry32(8881);
  for (let i = 0; i < REPLAY_OOD; i++) {
    generateOodSample64(i < 280 ? 'scribble' : 'noise', rngReplayOod, replayOodX, i * 4096);
  }
  const replayDigH = extractBackboneCache(baseW, replayDigX, REPLAY_DIGITS);
  const replayOodH = extractBackboneCache(baseW, replayOodX, REPLAY_OOD);
  const replayOodBaseAcc = scoreTop1OodFromH(baseW.headW, baseW.headb, 96, 11, replayOodH, REPLAY_OOD);

  // Build null-space eigendecomposition & automatic OOD detector profile strictly from replayH
  const { eig, oodSelectivity } = buildNullSpaceAndOodProfile(
    baseW.headW,
    replayDigH,
    REPLAY_DIGITS,
    replayOodH,
    REPLAY_OOD,
    96
  );

  const topOodUnits = Array.from({ length: 96 }, (_, j) => ({ j, s: oodSelectivity[j] }))
    .sort((a, b) => b.s - a.s)
    .slice(0, 10);
  console.log(
    'Auto-discovered top-10 OOD-detector units (Gamma_OOD):',
    topOodUnits.map((u) => `j${u.j}(${u.s.toFixed(2)})`).join(', ')
  );

  // 2-fold internal CV strictly on R_train (EXACT same folds as Slot 5 CWSR!)
  const cvFoldA = rTrain.filter((s) => (s.variant === 1 && s.slotId !== 'b2-ood-1') || s.slotId === 'b1-ood-1' || s.block === 'manual');
  const cvFoldB = rTrain.filter((s) => s.variant === 2 || s.slotId === 'b2-ood-1');
  const cvArrA = samplesToArrays(cvFoldA);
  const cvArrB = samplesToArrays(cvFoldB);
  const cvCacheA = extractBackboneCache(baseW, cvArrA.X, cvFoldA.length);
  const cvCacheB = extractBackboneCache(baseW, cvArrB.X, cvFoldB.length);

  console.log('Tuning CWSR-QP via 2-fold CV on R_train + val5k + replayOOD (ZERO R_test / Blind OOD access)...');
  let bestCfg = {
    ratio: 0.7,
    gammaBase: 0.05,
    betaOod: 10.0,
    lambdaOod: 0.5,
    lambdaNom: 0.5,
    score: -Infinity,
    cvAcc: 0,
    valAcc: 0,
    replayOodAcc: 0,
  };

  for (const ratio of [0.70, 0.85]) {
    const { Pperp } = buildPperp(eig, 96, ratio);
    for (const gammaBase of [0.02, 0.08, 0.25]) {
      for (const betaOod of [5.0, 20.0]) {
        for (const lambdaOod of [0.3, 1.5]) {
          for (const lambdaNom of [0.3, 1.0]) {
            const pA = solveCwsrQp({
              headW0: baseW.headW, headb0: baseW.headb, D: 96, C: 11,
              Pperp, oodSelectivity,
              H_rep: cvCacheA, y_rep: cvArrA.Y, nRep: cvFoldA.length,
              H_dig: replayDigH, y_dig: replayDigY, nDig: 300,
              H_ood: replayOodH, nOod: REPLAY_OOD,
              gammaBase, betaOod, lambdaOod, lambdaNom,
              maxIters: 60,
            });
            const evB = evaluateHead(pA.headW_new, pA.headb_new, 96, 11, cvCacheB, cvArrB.Y, cvFoldB.length);

            const pB = solveCwsrQp({
              headW0: baseW.headW, headb0: baseW.headb, D: 96, C: 11,
              Pperp, oodSelectivity,
              H_rep: cvCacheB, y_rep: cvArrB.Y, nRep: cvFoldB.length,
              H_dig: replayDigH, y_dig: replayDigY, nDig: 300,
              H_ood: replayOodH, nOod: REPLAY_OOD,
              gammaBase, betaOod, lambdaOod, lambdaNom,
              maxIters: 60,
            });
            const evA = evaluateHead(pB.headW_new, pB.headb_new, 96, 11, cvCacheA, cvArrA.Y, cvFoldA.length);

            const valA = evaluateHead(pA.headW_new, pA.headb_new, 96, 11, valCleanH, valCleanY, 5000).accuracy;
            const valB = evaluateHead(pB.headW_new, pB.headb_new, 96, 11, valCleanH, valCleanY, 5000).accuracy;
            const oodA = scoreTop1OodFromH(pA.headW_new, pA.headb_new, 96, 11, replayOodH, REPLAY_OOD);
            const oodB = scoreTop1OodFromH(pB.headW_new, pB.headb_new, 96, 11, replayOodH, REPLAY_OOD);

            const cvAcc = (evA.correct + evB.correct) / (evA.n + evB.n);
            const valAcc = 0.5 * (valA + valB);
            const replayOodAcc = 0.5 * (oodA + oodB);

            const minClean = valCleanBaseAcc - 0.015;
            const minOod = replayOodBaseAcc - 0.03;
            let score = cvAcc + 0.35 * valAcc + 0.35 * replayOodAcc;
            if (valAcc < minClean) score -= 4.0 * (minClean - valAcc);
            if (replayOodAcc < minOod) score -= 4.0 * (minOod - replayOodAcc);

            if (score > bestCfg.score) {
              bestCfg = { ratio, gammaBase, betaOod, lambdaOod, lambdaNom, score, cvAcc, valAcc, replayOodAcc };
            }
          }
        }
      }
    }
  }
  console.log('CWSR-QP 2-fold CV best:', JSON.stringify(bestCfg));

  // Final deterministic solve on full R_train = 82
  const { Pperp, rPrin } = buildPperp(eig, 96, bestCfg.ratio);
  const finalSol = solveCwsrQp({
    headW0: baseW.headW, headb0: baseW.headb, D: 96, C: 11,
    Pperp, oodSelectivity,
    H_rep: rTrainH, y_rep: rTrainArr.Y, nRep: rTrain.length,
    H_dig: replayDigH, y_dig: replayDigY, nDig: REPLAY_DIGITS,
    H_ood: replayOodH, nOod: REPLAY_OOD,
    gammaBase: bestCfg.gammaBase,
    betaOod: bestCfg.betaOod,
    lambdaOod: bestCfg.lambdaOod,
    lambdaNom: bestCfg.lambdaNom,
    maxIters: 150,
  });

  const qpW = cloneCnnWeights(baseW, 'exp_cwsr_qp');
  qpW.headW = finalSol.headW_new;
  qpW.headb = finalSol.headb_new;
  const qpBytes = JSON.stringify(encodeCnnWeightsPayload(qpW));
  const qpPath = path.join(root, 'experiment_v3', 'v3_r_cwsr_qp.json');
  fs.writeFileSync(qpPath, qpBytes);
  const qpSha256 = crypto.createHash('sha256').update(qpBytes).digest('hex');

  // Official strictly held-out evaluation (EXACT same test suites as Slots 1-7)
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
  const rTrainEv = evaluateHead(qpW.headW, qpW.headb, 96, 11, rTrainH, rTrainArr.Y, rTrain.length);
  const rTestEv = evaluateHead(qpW.headW, qpW.headb, 96, 11, rTestH, rTestArr.Y, rTest.length, rTestBaseEv.mask, false);
  const cleanEv = evaluateHead(qpW.headW, qpW.headb, 96, 11, testCleanH, testCleanY, 10000, testCleanBaseEv.mask, false);
  const narrowEv = evaluateHead(qpW.headW, qpW.headb, 96, 11, narrowH, testCleanY, 10000);
  const squashedEv = evaluateHead(qpW.headW, qpW.headb, 96, 11, squashedH, testCleanY, 10000);
  const rot45Ev = evaluateHead(qpW.headW, qpW.headb, 96, 11, rot45H, testCleanY, 10000);
  const thickEv = evaluateHead(qpW.headW, qpW.headb, 96, 11, thickH, testCleanY, 10000);
  const blindOod = scoreTop1OodFromH(qpW.headW, qpW.headb, 96, 11, oodBlindH, 1000);
  const noiseOod = scoreTop1OodFromH(qpW.headW, qpW.headb, 96, 11, oodNoiseH, 1000);
  const perBlock = evaluatePerBlock(rTest, rTestEv.preds);

  const outJson = {
    generatedAt: new Date().toISOString(),
    id: 'exp_cwsr_qp',
    slotOrder: 8,
    weightsFile: 'experiment_v3/v3_r_cwsr_qp.json',
    weightsSha256: qpSha256,
    autoTopOodUnits: topOodUnits,
    tuning: { ...bestCfg, rPrin, solveTimeMs: finalSol.timeMs },
    changedWeights: finalSol.changedWeights,
    timeSec: Number((finalSol.timeMs / 1000).toFixed(3)),
    rTrain: { n: rTrainEv.n, correct: rTrainEv.correct, accuracy: rTrainEv.accuracy },
    rTest: {
      n: rTestEv.n,
      correct: rTestEv.correct,
      accuracy: rTestEv.accuracy,
      wilson95: rTestEv.wilson95,
      loss: rTestEv.loss,
      flipsFixed: rTestEv.flipsFixed,
      flipsBroken: rTestEv.flipsBroken,
      mcnemarP: rTestEv.mcnemarP,
      perBlock,
    },
    mnistTest: {
      n: cleanEv.n,
      correct: cleanEv.correct,
      accuracy: cleanEv.accuracy,
      flipsFixed: cleanEv.flipsFixed,
      flipsBroken: cleanEv.flipsBroken,
    },
    domainMetrics: {
      clean: cleanEv.accuracy,
      narrow: narrowEv.accuracy,
      squashed: squashedEv.accuracy,
      rot45: rot45Ev.accuracy,
      thick: thickEv.accuracy,
      blindOod,
      noiseOod,
    },
    wallTimeSec: Number(((performance.now() - tStart) / 1000).toFixed(2)),
  };

  const outPath = path.join(root, 'experiment_v3', 'slot8_cwsr_qp_results.json');
  fs.writeFileSync(outPath, JSON.stringify(outJson, null, 2));

  console.log('\n=== [SLOT 8: ASYMMETRIC OOD-CONSTRAINED CWSR-QP OFFICIAL HELD-OUT RESULTS] ===');
  console.log(
    `8. CWSR-QP | dW=${finalSol.changedWeights} | rPrin=${rPrin}/96 | solve=${finalSol.timeMs} ms\n` +
      `   R_train = ${rTrainEv.correct}/${rTrainEv.n} (${(rTrainEv.accuracy * 100).toFixed(1)}%)\n` +
      `   R_test  = ${rTestEv.correct}/${rTestEv.n} (${(rTestEv.accuracy * 100).toFixed(1)}%, CI95=[${(rTestEv.wilson95[0] * 100).toFixed(1)}%, ${(rTestEv.wilson95[1] * 100).toFixed(1)}%], flips=+${rTestEv.flipsFixed}/-${rTestEv.flipsBroken}, p=${rTestEv.mcnemarP?.toExponential(2)})\n` +
      `   Blocks  = b1:${(perBlock.b1.accuracy * 100).toFixed(1)}% / b2:${(perBlock.b2.accuracy * 100).toFixed(1)}% / b3:${(perBlock.b3.accuracy * 100).toFixed(1)}% / b4:${(perBlock.b4.accuracy * 100).toFixed(1)}%\n` +
      `   MNIST   = ${(cleanEv.accuracy * 100).toFixed(2)}% (+${cleanEv.flipsFixed}/-${cleanEv.flipsBroken}) | Narrow=${(narrowEv.accuracy * 100).toFixed(1)}% | Squashed=${(squashedEv.accuracy * 100).toFixed(1)}% | Rot45=${(rot45Ev.accuracy * 100).toFixed(1)}% | Thick=${(thickEv.accuracy * 100).toFixed(1)}%\n` +
      `   OOD     = Blind OOD ${(blindOod * 100).toFixed(1)}% | Noise OOD ${(noiseOod * 100).toFixed(1)}%`
  );
  console.log(`Saved: ${outPath} & ${qpPath} (sha256=${qpSha256.slice(0, 12)}...)`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
