import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import zlib from 'node:zlib';
import {
  cloneCnnWeights,
  CNN_NUM_CLASSES,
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
  DISTORTION_FAMILIES_64,
  DistortionFamily64,
  generateOodSample64,
  mulberry32,
} from './distortions64.ts';
import {
  accumulateBackpropSingle,
  CnnAdamOptimizer,
  createCnnGradBuffers,
  createCnnTrainScratch,
  zeroGradBuffers,
} from '../train_v2/cnn64_trainer.ts';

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
  const sc = createForwardScratch();
  const H = new Float32Array(count * w.hiddenDim);
  const P = capturePooled ? new Float32Array(count * 512) : undefined;
  const tmpH = new Float32Array(w.hiddenDim);
  for (let i = 0; i < count; i++) {
    forwardCnnBackbone(x64, i * 4096, w, sc, tmpH);
    H.set(tmpH, i * w.hiddenDim);
    if (P) P.set(sc.p3, i * 512);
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
  let errConfSum = 0;
  let errCount = 0;
  let flipsFixed = 0;
  let flipsBroken = 0;
  const mask = returnMask ? new Uint8Array(count) : undefined;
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
    let sumExp = 0;
    for (let k = 0; k < numClasses; k++) sumExp += Math.exp(logits[k] - maxL);
    const probPred = 1 / sumExp;
    const label = y[i];
    totalLoss += maxL + Math.log(sumExp) - logits[label];
    const ok = pred === label ? 1 : 0;
    if (mask) mask[i] = ok;
    if (ok) {
      correct++;
    } else {
      errConfSum += probPred;
      errCount++;
    }
    if (baseMask) {
      if (baseMask[i] === 0 && ok === 1) flipsFixed++;
      if (baseMask[i] === 1 && ok === 0) flipsBroken++;
    }
  }

  return {
    n: count,
    correct,
    accuracy: correct / count,
    wilson95: wilsonCI(correct, count),
    loss: totalLoss / count,
    errorMeanConfidence: errCount > 0 ? errConfSum / errCount : 0,
    flipsFixed: baseMask ? flipsFixed : undefined,
    flipsBroken: baseMask ? flipsBroken : undefined,
    mcnemarP: baseMask ? mcnemarExactP(flipsFixed, flipsBroken) : undefined,
    mask,
  };
}

function trainHeadAdam(opts: {
  baseHeadW: Float32Array;
  baseHeadb: Float32Array;
  hiddenDim: number;
  numClasses: number;
  H: Float32Array;
  y: Uint8Array;
  count: number;
  epochs: number;
  lr: number;
  maskW?: Uint8Array;
  maskB?: Uint8Array;
  seed: number;
}) {
  const { baseHeadW, baseHeadb, hiddenDim, numClasses, H, y, count, epochs, lr, maskW, maskB, seed } = opts;
  const headW = new Float32Array(baseHeadW);
  const headb = new Float32Array(baseHeadb);
  const mW = new Float32Array(headW.length);
  const vW = new Float32Array(headW.length);
  const mB = new Float32Array(headb.length);
  const vB = new Float32Array(headb.length);
  const gW = new Float32Array(headW.length);
  const gB = new Float32Array(headb.length);

  const rng = mulberry32(seed);
  const order = new Int32Array(count);
  for (let i = 0; i < count; i++) order[i] = i;
  const logits = new Float64Array(numClasses);
  const probs = new Float64Array(numClasses);

  let step = 0;
  const batchSize = 64;
  for (let ep = 0; ep < epochs; ep++) {
    for (let i = count - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = order[i];
      order[i] = order[j];
      order[j] = tmp;
    }
    for (let start = 0; start < count; start += batchSize) {
      const end = Math.min(count, start + batchSize);
      const bLen = end - start;
      gW.fill(0);
      gB.fill(0);
      for (let b = start; b < end; b++) {
        const idx = order[b];
        const hOff = idx * hiddenDim;
        let maxL = -Infinity;
        for (let k = 0; k < numClasses; k++) {
          let s = headb[k];
          const row = k * hiddenDim;
          for (let j = 0; j < hiddenDim; j++) s += H[hOff + j] * headW[row + j];
          logits[k] = s;
          if (s > maxL) maxL = s;
        }
        let sumExp = 0;
        for (let k = 0; k < numClasses; k++) {
          const e = Math.exp(logits[k] - maxL);
          probs[k] = e;
          sumExp += e;
        }
        const label = y[idx];
        for (let k = 0; k < numClasses; k++) {
          const dl = probs[k] / sumExp - (k === label ? 1 : 0);
          gB[k] += dl;
          const row = k * hiddenDim;
          for (let j = 0; j < hiddenDim; j++) {
            const hj = H[hOff + j];
            if (hj !== 0) gW[row + j] += dl * hj;
          }
        }
      }
      step++;
      const bc1 = 1 - Math.pow(0.9, step);
      const bc2 = 1 - Math.pow(0.999, step);
      const invB = 1 / bLen;
      for (let i = 0; i < headW.length; i++) {
        if (maskW && !maskW[i]) continue;
        const gi = gW[i] * invB + 1e-4 * headW[i];
        mW[i] = 0.9 * mW[i] + 0.1 * gi;
        vW[i] = 0.999 * vW[i] + 0.001 * gi * gi;
        headW[i] -= lr * ((mW[i] / bc1) / (Math.sqrt(vW[i] / bc2) + 1e-8));
      }
      for (let k = 0; k < headb.length; k++) {
        if (maskB && !maskB[k]) continue;
        const gi = gB[k] * invB;
        mB[k] = 0.9 * mB[k] + 0.1 * gi;
        vB[k] = 0.999 * vB[k] + 0.001 * gi * gi;
        headb[k] -= lr * ((mB[k] / bc1) / (Math.sqrt(vB[k] / bc2) + 1e-8));
      }
    }
  }
  return { headW, headb };
}

// Jacobi symmetric eigendecomposition for D x D matrix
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
        const t = tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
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
      if (v > best) { best = v; pivRow = r; }
    }
    if (pivRow !== col) {
      for (let j = col; j < D; j++) {
        const tmp = M[col * D + j]; M[col * D + j] = M[pivRow * D + j]; M[pivRow * D + j] = tmp;
      }
      const tr = rhs[col]; rhs[col] = rhs[pivRow]; rhs[pivRow] = tr;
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

/**
 * Counterfactual Weight-Space Repair (CWSR Eq. 4 + Eq. 5/6) on CNN head (11 x 64).
 */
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
  topK: number | null;
}) {
  const t0 = performance.now();
  const { headW0, headb0, hiddenDim: D, numClasses: C, H_nom, nNom, H_rep, y_rep, nRep, nullKeepVarianceRatio, gamma, targetBoost, topK } = opts;

  // 1. Nominal covariance + projector P_perp = I - U_prin U_prin^T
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

  // 2. Identify tail counterfactual samples in R + compute DeltaU_target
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
      if (s > maxL) { maxL = s; pred = k; }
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
          dU_all[k * nRep + mIdx] = (targetPos - targetBoost) - logits[k];
        }
      }
    }
  }

  const M = tailIndices.length;
  const headW_new = new Float32Array(headW0);
  if (M === 0) {
    return { headW_new, headb_new: new Float32Array(headb0), rPrin, tailCount: 0, changedWeights: 0, timeMs: performance.now() - t0 };
  }

  // Right-projected covariance S_cov = P_perp H_tail H_tail^T P_perp + gamma * I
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
  // B = P_perp * S_inv * P_perp (D x D)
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

  // G_tail = dU_tail * H_tail^T (C x D)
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
  if (topK !== null && topK < C * D) {
    // Eq. 4 attribution scores over C*D
    const scores = new Float64Array(C * D);
    for (let m = 0; m < M; m++) {
      const hOff = tailIndices[m] * D;
      for (let k = 0; k < C; k++) {
        const du = Math.abs(dU_all[k * nRep + m]);
        if (du === 0) continue;
        for (let j = 0; j < D; j++) scores[k * D + j] += du * H_rep[hOff + j];
      }
    }
    const sorted = Array.from({ length: C * D }, (_, i) => i).sort((a, b) => scores[b] - scores[a]);
    const active = new Uint8Array(C * D);
    for (let i = 0; i < topK; i++) active[sorted[i]] = 1;

    // Solve Eq. 5 row-constrained subspace for each row k with active S_k
    const Z = new Float64Array(D * M);
    for (let j = 0; j < D; j++) {
      for (let m = 0; m < M; m++) Z[j * M + m] = PH[j * M + m]; // projected feature rows
    }
    for (let k = 0; k < C; k++) {
      const rowCols: number[] = [];
      for (let j = 0; j < D; j++) if (active[k * D + j]) rowCols.push(j);
      const sLen = rowCols.length;
      if (sLen === 0) continue;
      // Gram on subspace coordinates restricted to P_perp
      const Asub = new Float64Array(sLen * sLen);
      const bSub = new Float64Array(sLen);
      for (let a = 0; a < sLen; a++) {
        const ja = rowCols[a];
        Asub[a * sLen + a] = gamma;
        let rhs = 0;
        for (let m = 0; m < M; m++) rhs += dU_all[k * nRep + m] * Z[ja * M + m];
        bSub[a] = rhs;
        for (let b = a; b < sLen; b++) {
          const jb = rowCols[b];
          let s = 0;
          for (let m = 0; m < M; m++) s += Z[ja * M + m] * Z[jb * M + m];
          Asub[a * sLen + b] += s;
          if (a !== b) Asub[b * sLen + a] += s;
        }
      }
      const xSub = solveLinearSystem(Asub, bSub, sLen);
      for (let a = 0; a < sLen; a++) {
        const idx = k * D + rowCols[a];
        headW_new[idx] += xSub[a];
        if (Math.abs(xSub[a]) > 1e-7) changedWeights++;
      }
    }
  } else {
    for (let i = 0; i < C * D; i++) {
      headW_new[i] += dW_full[i];
      if (Math.abs(dW_full[i]) > 1e-7) changedWeights++;
    }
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

function computeAuroc(idScores: number[], oodScores: number[]): { auroc: number; fprAt95: number } {
  const idSorted = [...idScores].sort((a, b) => a - b);
  const thrIdx = Math.max(0, Math.floor(idSorted.length * 0.05));
  const thr95 = idSorted[thrIdx]; // 95% ID kept above this threshold (higher score = more ID)
  let fp = 0;
  for (const s of oodScores) if (s >= thr95) fp++;
  const fprAt95 = fp / oodScores.length;

  // Mann-Whitney U for AUROC
  const combined: Array<{ s: number; isId: number }> = [
    ...idScores.map((s) => ({ s, isId: 1 })),
    ...oodScores.map((s) => ({ s, isId: 0 })),
  ].sort((a, b) => a.s - b.s);
  let rankSum = 0;
  let i = 0;
  while (i < combined.length) {
    let j = i;
    while (j + 1 < combined.length && combined[j + 1].s === combined[i].s) j++;
    const avgRank = (i + j) / 2 + 1;
    for (let t = i; t <= j; t++) {
      if (combined[t].isId) rankSum += avgRank;
    }
    i = j + 1;
  }
  const nId = idScores.length;
  const nOod = oodScores.length;
  const u = rankSum - (nId * (nId + 1)) / 2;
  return { auroc: u / (nId * nOod), fprAt95 };
}

function main() {
  const tStart = performance.now();
  const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
  const rawDir = path.join(root, 'data', 'raw');

  console.log('Loading baseline cnn-64-11 + MNIST raw archives...');
  const basePayload = JSON.parse(
    fs.readFileSync(path.join(root, 'public', 'weights', 'v2_baseline_cnn.json'), 'utf-8')
  ) as CnnWeightsPayload;
  const baseW = decodeCnnWeightsPayload(basePayload);
  const baseCheckpoint = JSON.parse(
    fs.readFileSync(path.join(root, 'train_v2', 'checkpoint_v2_baseline.json'), 'utf-8')
  );

  const trainAll28 = readIdxImages(path.join(rawDir, 'train-images-idx3-ubyte.gz'));
  const trainAllY = readIdxLabels(path.join(rawDir, 'train-labels-idx1-ubyte.gz'));
  const testClean28 = readIdxImages(path.join(rawDir, 't10k-images-idx3-ubyte.gz'));
  const testCleanY = readIdxLabels(path.join(rawDir, 't10k-labels-idx1-ubyte.gz'));
  const fashion28 = readIdxImages(path.join(rawDir, 'fashion-t10k-images-idx3-ubyte.gz'));

  // Reconstruct deterministic 55k / 5k val split (seed 42)
  const rngSplit = mulberry32(42);
  const perm = new Int32Array(60000);
  for (let i = 0; i < 60000; i++) perm[i] = i;
  for (let i = 59999; i > 0; i--) {
    const j = Math.floor(rngSplit() * (i + 1));
    const tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
  }
  const train55k = perm.slice(0, 55000);
  const val5k = perm.slice(55000, 60000);

  // Upsample val & test clean to 64x64
  const valCleanX = new Float32Array(5000 * 4096);
  const valCleanY = new Uint8Array(5000);
  for (let i = 0; i < 5000; i++) {
    upsample28To64(trainAll28, val5k[i] * 784, valCleanX, i * 4096);
    valCleanY[i] = trainAllY[val5k[i]];
  }
  const valCleanH = extractBackboneCache(baseW, valCleanX, 5000).H;

  const testCleanX = new Float32Array(10000 * 4096);
  for (let i = 0; i < 10000; i++) upsample28To64(testClean28, i * 784, testCleanX, i * 4096);
  const testCleanCache = extractBackboneCache(baseW, testCleanX, 10000, true);
  const testCleanH = testCleanCache.H;

  // Replay 1000 clean + 150 OOD noise (seed 0)
  const rngReplay = mulberry32(0);
  const rOrder = new Int32Array(55000);
  for (let i = 0; i < 55000; i++) rOrder[i] = i;
  for (let i = 54999; i > 0; i--) {
    const j = Math.floor(rngReplay() * (i + 1));
    const tmp = rOrder[i]; rOrder[i] = rOrder[j]; rOrder[j] = tmp;
  }
  const replayUsed = new Set<number>();
  const REPLAY_DIGITS = 1000;
  const REPLAY_OOD = 150;
  const replayX = new Float32Array((REPLAY_DIGITS + REPLAY_OOD) * 4096);
  const replayY = new Uint8Array(REPLAY_DIGITS + REPLAY_OOD);
  for (let i = 0; i < REPLAY_DIGITS; i++) {
    const idx = train55k[rOrder[i]];
    replayUsed.add(idx);
    upsample28To64(trainAll28, idx * 784, replayX, i * 4096);
    replayY[i] = trainAllY[idx];
  }
  const rngReplayOod = mulberry32(8881);
  for (let i = 0; i < REPLAY_OOD; i++) {
    generateOodSample64('noise', rngReplayOod, replayX, (REPLAY_DIGITS + i) * 4096);
    replayY[REPLAY_DIGITS + i] = CNN_OOD_CLASS;
  }
  const replayCache = extractBackboneCache(baseW, replayX, REPLAY_DIGITS + REPLAY_OOD, true);
  const nonReplayTrain = Array.from(train55k).filter((idx) => !replayUsed.has(idx));

  const buildDistortedSet = (srcX: Float32Array, count: number, family: DistortionFamily64) => {
    const out = new Float32Array(count * 4096);
    for (let i = 0; i < count; i++) applyDistortion64(srcX, i * 4096, family, out, i * 4096);
    return out;
  };

  const buildRepairSet = (family: DistortionFamily64, seed: number) => {
    const rngR = mulberry32(seed * 10007 + family.charCodeAt(0) * 97);
    const pool = new Int32Array(nonReplayTrain);
    for (let i = pool.length - 1; i > 0; i--) {
      const j = Math.floor(rngR() * (i + 1));
      const tmp = pool[i]; pool[i] = pool[j]; pool[j] = tmp;
    }
    const rX = new Float32Array(1000 * 4096);
    const rY = new Uint8Array(1000);
    const tmpClean = new Float32Array(4096);
    for (let i = 0; i < 1000; i++) {
      const idx = pool[i];
      upsample28To64(trainAll28, idx * 784, tmpClean, 0);
      applyDistortion64(tmpClean, 0, family, rX, i * 4096);
      rY[i] = trainAllY[idx];
    }
    const cache = extractBackboneCache(baseW, rX, 1000, true);
    return { rX, rY, rH: cache.H, rP: cache.P! };
  };

  // ==========================================================
  // CLASS 1: Reference CNN Breakage Curves (test_clean + 6 families)
  // ==========================================================
  console.log('\n[Class 1] Evaluating Reference CNN A0 breakage curves...');
  const baseCleanEval = evaluateHead(baseW.headW, baseW.headb, 64, 11, testCleanH, testCleanY, 10000, undefined, true);
  const breakageCurves: Record<string, any> = {
    clean: {
      n: baseCleanEval.n,
      correct: baseCleanEval.correct,
      accuracy: baseCleanEval.accuracy,
      wilson95: baseCleanEval.wilson95,
      loss: baseCleanEval.loss,
      errorMeanConfidence: baseCleanEval.errorMeanConfidence,
    },
  };
  const testFamCaches: Record<DistortionFamily64, { X: Float32Array; H: Float32Array; baseEval: ReturnType<typeof evaluateHead> }> = {} as any;
  for (const fam of DISTORTION_FAMILIES_64) {
    const famX = buildDistortedSet(testCleanX, 10000, fam);
    const famH = extractBackboneCache(baseW, famX, 10000).H;
    const ev = evaluateHead(baseW.headW, baseW.headb, 64, 11, famH, testCleanY, 10000, undefined, true);
    testFamCaches[fam] = { X: famX, H: famH, baseEval: ev };
    breakageCurves[fam] = {
      n: ev.n,
      correct: ev.correct,
      accuracy: ev.accuracy,
      wilson95: ev.wilson95,
      loss: ev.loss,
      errorMeanConfidence: ev.errorMeanConfidence,
    };
    console.log(`  A0 ${fam.padEnd(7)}: ${(ev.accuracy * 100).toFixed(2)}%`);
  }

  // Tune hyperparams on VAL_clean + VAL_narrow (zero test leakage!)
  const valNarrowX = buildDistortedSet(valCleanX, 5000, 'narrow');
  const valNarrowH = extractBackboneCache(baseW, valNarrowX, 5000).H;
  const repNarrow0 = buildRepairSet('narrow', 0);

  let bestA1Lr = 0.015;
  let bestA1Score = -Infinity;
  const combinedH_valTune = new Float32Array((1000 + REPLAY_DIGITS + REPLAY_OOD) * 64);
  combinedH_valTune.set(repNarrow0.rH, 0);
  combinedH_valTune.set(replayCache.H, 1000 * 64);
  const combinedY_valTune = new Uint8Array(1000 + REPLAY_DIGITS + REPLAY_OOD);
  combinedY_valTune.set(repNarrow0.rY, 0);
  combinedY_valTune.set(replayY, 1000);

  for (const lr of [0.005, 0.01, 0.02, 0.04]) {
    const trained = trainHeadAdam({
      baseHeadW: baseW.headW,
      baseHeadb: baseW.headb,
      hiddenDim: 64,
      numClasses: 11,
      H: combinedH_valTune,
      y: combinedY_valTune,
      count: combinedY_valTune.length,
      epochs: 25,
      lr,
      seed: 101,
    });
    const vn = evaluateHead(trained.headW, trained.headb, 64, 11, valNarrowH, valCleanY, 5000);
    const vc = evaluateHead(trained.headW, trained.headb, 64, 11, valCleanH, valCleanY, 5000);
    const score = vn.accuracy + 0.6 * vc.accuracy;
    if (score > bestA1Score) { bestA1Score = score; bestA1Lr = lr; }
  }

  let bestCwsrCfg = { ratio: 0.9, gamma: 150, boost: 2.0, score: -Infinity };
  for (const ratio of [0.85, 0.90, 0.95]) {
    for (const gamma of [50, 150, 400, 800]) {
      for (const boost of [2.0, 4.0]) {
        const res = applyCwsrCnnPatch({
          headW0: baseW.headW,
          headb0: baseW.headb,
          hiddenDim: 64,
          numClasses: 11,
          H_nom: replayCache.H,
          nNom: REPLAY_DIGITS + REPLAY_OOD,
          H_rep: repNarrow0.rH,
          y_rep: repNarrow0.rY,
          nRep: 1000,
          nullKeepVarianceRatio: ratio,
          gamma,
          targetBoost: boost,
          topK: null,
        });
        const vn = evaluateHead(res.headW_new, res.headb_new, 64, 11, valNarrowH, valCleanY, 5000);
        const vc = evaluateHead(res.headW_new, res.headb_new, 64, 11, valCleanH, valCleanY, 5000);
        const score = vc.accuracy >= 0.975 ? vn.accuracy + 0.5 * vc.accuracy : vn.accuracy - 2.5 * (0.975 - vc.accuracy);
        if (score > bestCwsrCfg.score) bestCwsrCfg = { ratio, gamma, boost, score };
      }
    }
  }
  console.log(`Val-tuned hyperparams -> A1 lr=${bestA1Lr}, CWSR=${JSON.stringify(bestCwsrCfg)}`);

  // Helper to strip internal mask before JSON
  const stripEval = (ev: ReturnType<typeof evaluateHead>) => {
    const { mask, ...rest } = ev;
    return rest;
  };

  // ==========================================================
  // CLASS 2, 3, 4 across distortion families
  // ==========================================================
  const classicRepair: Record<string, any> = {};
  const sparseExpertA5: Record<string, any> = {};
  const cwsrResults: Record<string, any> = {};

  let savedA1Narrow: DecodedCnnWeights | null = null;
  let savedA2Narrow: DecodedCnnWeights | null = null;
  let savedA5Narrow: DecodedCnnWeights | null = null;
  let savedCwsrNarrow: DecodedCnnWeights | null = null;
  let savedCwsrRot45: DecodedCnnWeights | null = null;

  for (const fam of DISTORTION_FAMILIES_64) {
    const rep = fam === 'narrow' ? repNarrow0 : buildRepairSet(fam, 0);
    const combCount = 1000 + REPLAY_DIGITS + REPLAY_OOD;
    const combH = new Float32Array(combCount * 64);
    combH.set(rep.rH, 0);
    combH.set(replayCache.H, 1000 * 64);
    const combY = new Uint8Array(combCount);
    combY.set(rep.rY, 0);
    combY.set(replayY, 1000);

    // A1 Head-only (715 weights)
    const tA1 = performance.now();
    const a1Head = trainHeadAdam({
      baseHeadW: baseW.headW,
      baseHeadb: baseW.headb,
      hiddenDim: 64,
      numClasses: 11,
      H: combH,
      y: combY,
      count: combCount,
      epochs: 25,
      lr: bestA1Lr,
      seed: 202,
    });
    const a1TimeSec = (performance.now() - tA1) / 1000;
    const a1FamEv = evaluateHead(a1Head.headW, a1Head.headb, 64, 11, testFamCaches[fam].H, testCleanY, 10000, testFamCaches[fam].baseEval.mask);
    const a1CleanEv = evaluateHead(a1Head.headW, a1Head.headb, 64, 11, testCleanH, testCleanY, 10000, baseCleanEval.mask);

    if (fam === 'narrow') {
      savedA1Narrow = cloneCnnWeights(baseW, 'a1_narrow_head');
      savedA1Narrow.headW = a1Head.headW;
      savedA1Narrow.headb = a1Head.headb;
    }

    // A2 Full CNN fine-tune on key families (narrow, rot45, thick, wide, shear, rot90)
    const tA2 = performance.now();
    const a2W = cloneCnnWeights(baseW, `a2_${fam}_full`);
    const combX = new Float32Array(combCount * 4096);
    combX.set(rep.rX, 0);
    combX.set(replayX, 1000 * 4096);
    const scTrain = createCnnTrainScratch(64, 11);
    const gBuf = createCnnGradBuffers(64, 11);
    const optA2 = new CnnAdamOptimizer(64, 11);
    const rngA2 = mulberry32(303 + fam.charCodeAt(0));
    const orderA2 = new Int32Array(combCount);
    for (let i = 0; i < combCount; i++) orderA2[i] = i;

    for (let ep = 0; ep < 3; ep++) {
      for (let i = combCount - 1; i > 0; i--) {
        const j = Math.floor(rngA2() * (i + 1));
        const tmp = orderA2[i]; orderA2[i] = orderA2[j]; orderA2[j] = tmp;
      }
      for (let start = 0; start < combCount; start += 64) {
        const end = Math.min(combCount, start + 64);
        zeroGradBuffers(gBuf);
        for (let b = start; b < end; b++) {
          const idx = orderA2[b];
          accumulateBackpropSingle(combX, idx * 4096, combY[idx], 1.0, a2W, scTrain, gBuf, false);
        }
        optA2.apply(a2W, gBuf, end - start, 0.0008, 1e-4, false);
      }
    }
    const a2TimeSec = (performance.now() - tA2) / 1000;
    const a2FamH = extractBackboneCache(a2W, testFamCaches[fam].X, 10000).H;
    const a2CleanH = extractBackboneCache(a2W, testCleanX, 10000).H;
    const a2FamEv = evaluateHead(a2W.headW, a2W.headb, 64, 11, a2FamH, testCleanY, 10000, testFamCaches[fam].baseEval.mask);
    const a2CleanEv = evaluateHead(a2W.headW, a2W.headb, 64, 11, a2CleanH, testCleanY, 10000, baseCleanEval.mask);
    if (fam === 'narrow') savedA2Narrow = cloneCnnWeights(a2W, 'a2_narrow_full');

    // A3 Random control matched to A1 L2 norm
    let dNormSq = 0;
    for (let i = 0; i < a1Head.headW.length; i++) {
      const d = a1Head.headW[i] - baseW.headW[i];
      dNormSq += d * d;
    }
    const a3W = new Float32Array(baseW.headW);
    const rngRand = mulberry32(909 + fam.charCodeAt(0));
    const noise = new Float32Array(a3W.length);
    let nNormSq = 0;
    for (let i = 0; i < noise.length; i++) {
      const v = rngRand() - 0.5;
      noise[i] = v;
      nNormSq += v * v;
    }
    const nScale = Math.sqrt(dNormSq / Math.max(1e-12, nNormSq));
    for (let i = 0; i < a3W.length; i++) a3W[i] += noise[i] * nScale;
    const a3FamEv = evaluateHead(a3W, baseW.headb, 64, 11, testFamCaches[fam].H, testCleanY, 10000, testFamCaches[fam].baseEval.mask);
    const a3CleanEv = evaluateHead(a3W, baseW.headb, 64, 11, testCleanH, testCleanY, 10000, baseCleanEval.mask);

    classicRepair[fam] = {
      A1: { changedWeights: 715, timeSec: Number(a1TimeSec.toFixed(3)), family: stripEval(a1FamEv), clean: stripEval(a1CleanEv) },
      A2: { changedWeights: basePayload.architecture.parameterCount, timeSec: Number(a2TimeSec.toFixed(3)), family: stripEval(a2FamEv), clean: stripEval(a2CleanEv) },
      A3: { changedWeights: 704, timeSec: 0.001, family: stripEval(a3FamEv), clean: stripEval(a3CleanEv) },
    };

    // Class 3: Sparse Top-50 (A5b gradient-guided selection on headW)
    const tA5 = performance.now();
    const gAccum = new Float64Array(11 * 64);
    const logitsTmp = new Float64Array(11);
    const probsTmp = new Float64Array(11);
    for (let n = 0; n < 1000; n++) {
      const hOff = n * 64;
      let maxL = -Infinity;
      for (let k = 0; k < 11; k++) {
        let s = baseW.headb[k];
        for (let j = 0; j < 64; j++) s += rep.rH[hOff + j] * baseW.headW[k * 64 + j];
        logitsTmp[k] = s;
        if (s > maxL) maxL = s;
      }
      let sumE = 0;
      for (let k = 0; k < 11; k++) { const e = Math.exp(logitsTmp[k] - maxL); probsTmp[k] = e; sumE += e; }
      const label = rep.rY[n];
      for (let k = 0; k < 11; k++) {
        const dl = probsTmp[k] / sumE - (k === label ? 1 : 0);
        for (let j = 0; j < 64; j++) gAccum[k * 64 + j] += Math.abs(dl * rep.rH[hOff + j]);
      }
    }
    const top50Idx = Array.from({ length: 11 * 64 }, (_, i) => i).sort((a, b) => gAccum[b] - gAccum[a]).slice(0, 50);
    const maskW50 = new Uint8Array(11 * 64);
    for (const idx of top50Idx) maskW50[idx] = 1;
    const maskB0 = new Uint8Array(11);
    const a5Head = trainHeadAdam({
      baseHeadW: baseW.headW,
      baseHeadb: baseW.headb,
      hiddenDim: 64,
      numClasses: 11,
      H: combH,
      y: combY,
      count: combCount,
      epochs: 40,
      lr: bestA1Lr * 1.5,
      maskW: maskW50,
      maskB: maskB0,
      seed: 505,
    });
    const a5TimeSec = (performance.now() - tA5) / 1000;
    const a5FamEv = evaluateHead(a5Head.headW, a5Head.headb, 64, 11, testFamCaches[fam].H, testCleanY, 10000, testFamCaches[fam].baseEval.mask);
    const a5CleanEv = evaluateHead(a5Head.headW, a5Head.headb, 64, 11, testCleanH, testCleanY, 10000, baseCleanEval.mask);
    sparseExpertA5[fam] = {
      budget: 50,
      changedWeights: 50,
      timeSec: Number(a5TimeSec.toFixed(3)),
      family: stripEval(a5FamEv),
      clean: stripEval(a5CleanEv),
    };
    if (fam === 'narrow') {
      savedA5Narrow = cloneCnnWeights(baseW, 'a5b_narrow_50');
      savedA5Narrow.headW = a5Head.headW;
      savedA5Narrow.headb = a5Head.headb;
    }

    // Class 4: CWSR Eq. 6 (640/704 head weights) + CWSR Top-50
    const cwsrTop50 = applyCwsrCnnPatch({
      headW0: baseW.headW,
      headb0: baseW.headb,
      hiddenDim: 64,
      numClasses: 11,
      H_nom: replayCache.H,
      nNom: REPLAY_DIGITS + REPLAY_OOD,
      H_rep: rep.rH,
      y_rep: rep.rY,
      nRep: 1000,
      nullKeepVarianceRatio: bestCwsrCfg.ratio,
      gamma: bestCwsrCfg.gamma,
      targetBoost: bestCwsrCfg.boost,
      topK: 50,
    });
    const cwsrEq6 = applyCwsrCnnPatch({
      headW0: baseW.headW,
      headb0: baseW.headb,
      hiddenDim: 64,
      numClasses: 11,
      H_nom: replayCache.H,
      nNom: REPLAY_DIGITS + REPLAY_OOD,
      H_rep: rep.rH,
      y_rep: rep.rY,
      nRep: 1000,
      nullKeepVarianceRatio: bestCwsrCfg.ratio,
      gamma: bestCwsrCfg.gamma,
      targetBoost: bestCwsrCfg.boost,
      topK: null,
    });
    const cwsr50Fam = evaluateHead(cwsrTop50.headW_new, cwsrTop50.headb_new, 64, 11, testFamCaches[fam].H, testCleanY, 10000, testFamCaches[fam].baseEval.mask);
    const cwsr50Clean = evaluateHead(cwsrTop50.headW_new, cwsrTop50.headb_new, 64, 11, testCleanH, testCleanY, 10000, baseCleanEval.mask);
    const cwsr6Fam = evaluateHead(cwsrEq6.headW_new, cwsrEq6.headb_new, 64, 11, testFamCaches[fam].H, testCleanY, 10000, testFamCaches[fam].baseEval.mask);
    const cwsr6Clean = evaluateHead(cwsrEq6.headW_new, cwsrEq6.headb_new, 64, 11, testCleanH, testCleanY, 10000, baseCleanEval.mask);

    cwsrResults[fam] = {
      baselineFamilyAcc: testFamCaches[fam].baseEval.accuracy,
      cwsrTop50: {
        changedWeights: cwsrTop50.changedWeights,
        rPrin: cwsrTop50.rPrin,
        timeMs: cwsrTop50.timeMs,
        family: stripEval(cwsr50Fam),
        clean: stripEval(cwsr50Clean),
      },
      cwsrFullEq6: {
        changedWeights: cwsrEq6.changedWeights,
        rPrin: cwsrEq6.rPrin,
        timeMs: cwsrEq6.timeMs,
        family: stripEval(cwsr6Fam),
        clean: stripEval(cwsr6Clean),
      },
    };
    if (fam === 'narrow') {
      savedCwsrNarrow = cloneCnnWeights(baseW, 'cwsr_narrow');
      savedCwsrNarrow.headW = cwsrEq6.headW_new;
      savedCwsrNarrow.headb = cwsrEq6.headb_new;
    }
    if (fam === 'rot45') {
      savedCwsrRot45 = cloneCnnWeights(baseW, 'cwsr_rot45');
      savedCwsrRot45.headW = cwsrEq6.headW_new;
      savedCwsrRot45.headb = cwsrEq6.headb_new;
    }

    console.log(
      `[${fam.padEnd(6)}] A0=${(testFamCaches[fam].baseEval.accuracy * 100).toFixed(2)}% | ` +
        `A1=${(a1FamEv.accuracy * 100).toFixed(2)}% (cl=${(a1CleanEv.accuracy * 100).toFixed(2)}%) | ` +
        `A2=${(a2FamEv.accuracy * 100).toFixed(2)}% (cl=${(a2CleanEv.accuracy * 100).toFixed(2)}%) | ` +
        `A5b=${(a5FamEv.accuracy * 100).toFixed(2)}% | ` +
        `CWSR-Eq6=${(cwsr6Fam.accuracy * 100).toFixed(2)}% (cl=${(cwsr6Clean.accuracy * 100).toFixed(2)}%, ${cwsrEq6.timeMs}ms)`
    );
  }

  // ==========================================================
  // CLASS 5a: A6 Hidden Layer Expansion (+16 prototype neurons on rot90)
  // ==========================================================
  console.log('\n[Class 5a] Running A6 Hidden Layer Expansion (+16 prototype neurons on rot90)...');
  const tA6 = performance.now();
  const repRot90 = buildRepairSet('rot90', 0);
  const K_ADD = 16;
  const H_NEW = 64 + K_ADD;
  const a6W = cloneCnnWeights(baseW, 'a6_rot90_proto');
  a6W.hiddenDim = H_NEW;
  a6W.fc1W = new Float32Array(H_NEW * 512);
  a6W.fc1W.set(baseW.fc1W, 0);
  a6W.fc1b = new Float32Array(H_NEW);
  a6W.fc1b.set(baseW.fc1b, 0);
  a6W.headW = new Float32Array(11 * H_NEW);
  a6W.headb = new Float32Array(baseW.headb);
  for (let k = 0; k < 11; k++) {
    a6W.headW.set(baseW.headW.subarray(k * 64, (k + 1) * 64), k * H_NEW);
  }

  // Prototype init for +16 neurons from pooled features (mean_wrong - mean_correct per digit/group)
  const wrongSums = Array.from({ length: 10 }, () => new Float64Array(512));
  const wrongCnts = new Int32Array(10);
  const rightSums = Array.from({ length: 10 }, () => new Float64Array(512));
  const rightCnts = new Int32Array(10);

  for (let n = 0; n < 1000; n++) {
    const hOff = n * 64;
    let maxL = -Infinity;
    let pred = 0;
    for (let k = 0; k < 11; k++) {
      let s = baseW.headb[k];
      for (let j = 0; j < 64; j++) s += repRot90.rH[hOff + j] * baseW.headW[k * 64 + j];
      if (s > maxL) { maxL = s; pred = k; }
    }
    const label = repRot90.rY[n];
    const pOff = n * 512;
    if (pred === label) {
      rightCnts[label]++;
      for (let i = 0; i < 512; i++) rightSums[label][i] += repRot90.rP[pOff + i];
    } else {
      wrongCnts[label]++;
      for (let i = 0; i < 512; i++) wrongSums[label][i] += repRot90.rP[pOff + i];
    }
  }
  const rngProto = mulberry32(616);
  for (let m = 0; m < K_ADD; m++) {
    const c = m % 10;
    const row = (64 + m) * 512;
    let norm2 = 0;
    for (let i = 0; i < 512; i++) {
      const mw = wrongCnts[c] > 0 ? wrongSums[c][i] / wrongCnts[c] : 0;
      const mc = rightCnts[c] > 0 ? rightSums[c][i] / rightCnts[c] : 0;
      const v = mw - mc + (rngProto() - 0.5) * 0.05;
      a6W.fc1W[row + i] = v;
      norm2 += v * v;
    }
    const invN = 1 / Math.max(1e-6, Math.sqrt(norm2));
    for (let i = 0; i < 512; i++) a6W.fc1W[row + i] *= invN;
    a6W.fc1b[64 + m] = 0;
  }

  // Freeze base backbone + neurons 0..63; train ONLY new 16 fc1 neurons + headW[*, 64..79]
  const totalCombA6 = 1000 + REPLAY_DIGITS + REPLAY_OOD;
  const combP = new Float32Array(totalCombA6 * 512);
  combP.set(repRot90.rP, 0);
  combP.set(replayCache.P!, 1000 * 512);
  const combY_a6 = new Uint8Array(totalCombA6);
  combY_a6.set(repRot90.rY, 0);
  combY_a6.set(replayY, 1000);
  const combH_base = new Float32Array(totalCombA6 * 64);
  combH_base.set(repRot90.rH, 0);
  combH_base.set(replayCache.H, 1000 * 64);

  const mFcNew = new Float32Array(K_ADD * 512);
  const vFcNew = new Float32Array(K_ADD * 512);
  const mFcB = new Float32Array(K_ADD);
  const vFcB = new Float32Array(K_ADD);
  const mHeadA6 = new Float32Array(11 * H_NEW);
  const vHeadA6 = new Float32Array(11 * H_NEW);
  const gFcNew = new Float32Array(K_ADD * 512);
  const gFcB = new Float32Array(K_ADD);
  const gHeadA6 = new Float32Array(11 * H_NEW);

  const orderA6 = new Int32Array(totalCombA6);
  for (let i = 0; i < totalCombA6; i++) orderA6[i] = i;
  const hFullTmp = new Float32Array(H_NEW);
  const dhTmp = new Float32Array(H_NEW);
  const lA6 = new Float64Array(11);
  const pA6 = new Float64Array(11);
  let a6Step = 0;

  for (let ep = 0; ep < 30; ep++) {
    for (let i = totalCombA6 - 1; i > 0; i--) {
      const j = Math.floor(rngProto() * (i + 1));
      const tmp = orderA6[i]; orderA6[i] = orderA6[j]; orderA6[j] = tmp;
    }
    for (let start = 0; start < totalCombA6; start += 64) {
      const end = Math.min(totalCombA6, start + 64);
      const bLen = end - start;
      gFcNew.fill(0);
      gFcB.fill(0);
      gHeadA6.fill(0);
      for (let b = start; b < end; b++) {
        const idx = orderA6[b];
        hFullTmp.set(combH_base.subarray(idx * 64, (idx + 1) * 64), 0);
        const pOff = idx * 512;
        for (let m = 0; m < K_ADD; m++) {
          let s = a6W.fc1b[64 + m];
          const row = (64 + m) * 512;
          for (let i = 0; i < 512; i++) s += combP[pOff + i] * a6W.fc1W[row + i];
          hFullTmp[64 + m] = s > 0 ? s : 0;
        }
        let maxL = -Infinity;
        for (let k = 0; k < 11; k++) {
          let s = a6W.headb[k];
          const row = k * H_NEW;
          for (let j = 0; j < H_NEW; j++) s += hFullTmp[j] * a6W.headW[row + j];
          lA6[k] = s;
          if (s > maxL) maxL = s;
        }
        let sumE = 0;
        for (let k = 0; k < 11; k++) { const e = Math.exp(lA6[k] - maxL); pA6[k] = e; sumE += e; }
        dhTmp.fill(0);
        const label = combY_a6[idx];
        for (let k = 0; k < 11; k++) {
          const dl = pA6[k] / sumE - (k === label ? 1 : 0);
          const row = k * H_NEW;
          for (let j = 64; j < H_NEW; j++) {
            gHeadA6[row + j] += dl * hFullTmp[j];
            dhTmp[j] += dl * a6W.headW[row + j];
          }
        }
        for (let m = 0; m < K_ADD; m++) {
          if (hFullTmp[64 + m] <= 0) continue;
          const d = dhTmp[64 + m];
          gFcB[m] += d;
          const gRow = m * 512;
          for (let i = 0; i < 512; i++) gFcNew[gRow + i] += d * combP[pOff + i];
        }
      }
      a6Step++;
      const bc1 = 1 - Math.pow(0.9, a6Step);
      const bc2 = 1 - Math.pow(0.999, a6Step);
      const invB = 1 / bLen;
      const lrA6 = 0.01;
      for (let m = 0; m < K_ADD; m++) {
        const gb = gFcB[m] * invB;
        mFcB[m] = 0.9 * mFcB[m] + 0.1 * gb;
        vFcB[m] = 0.999 * vFcB[m] + 0.001 * gb * gb;
        a6W.fc1b[64 + m] -= lrA6 * ((mFcB[m] / bc1) / (Math.sqrt(vFcB[m] / bc2) + 1e-8));
        const baseRow = (64 + m) * 512;
        const gRow = m * 512;
        for (let i = 0; i < 512; i++) {
          const gi = gFcNew[gRow + i] * invB + 1e-4 * a6W.fc1W[baseRow + i];
          mFcNew[gRow + i] = 0.9 * mFcNew[gRow + i] + 0.1 * gi;
          vFcNew[gRow + i] = 0.999 * vFcNew[gRow + i] + 0.001 * gi * gi;
          a6W.fc1W[baseRow + i] -= lrA6 * ((mFcNew[gRow + i] / bc1) / (Math.sqrt(vFcNew[gRow + i] / bc2) + 1e-8));
        }
      }
      for (let k = 0; k < 11; k++) {
        const row = k * H_NEW;
        for (let j = 64; j < H_NEW; j++) {
          const idx = row + j;
          const gi = gHeadA6[idx] * invB + 1e-4 * a6W.headW[idx];
          mHeadA6[idx] = 0.9 * mHeadA6[idx] + 0.1 * gi;
          vHeadA6[idx] = 0.999 * vHeadA6[idx] + 0.001 * gi * gi;
          a6W.headW[idx] -= lrA6 * ((mHeadA6[idx] / bc1) / (Math.sqrt(vHeadA6[idx] / bc2) + 1e-8));
        }
      }
    }
  }
  const a6TimeSec = (performance.now() - tA6) / 1000;
  const a6Rot90H = extractBackboneCache(a6W, testFamCaches.rot90.X, 10000).H;
  const a6CleanH = extractBackboneCache(a6W, testCleanX, 10000).H;
  const a6Rot90Ev = evaluateHead(a6W.headW, a6W.headb, H_NEW, 11, a6Rot90H, testCleanY, 10000, testFamCaches.rot90.baseEval.mask);
  const a6CleanEv = evaluateHead(a6W.headW, a6W.headb, H_NEW, 11, a6CleanH, testCleanY, 10000, baseCleanEval.mask);
  console.log(`  A6 (+16 proto rot90): ${(a6Rot90Ev.accuracy * 100).toFixed(2)}% (clean=${(a6CleanEv.accuracy * 100).toFixed(2)}%, ${a6TimeSec.toFixed(2)}s)`);

  // ==========================================================
  // CLASS 5b: A8 OOD Rejection Benchmark (Unseen noise, scribbles, Fashion-MNIST)
  // ==========================================================
  console.log('\n[Class 5b] Evaluating OOD Rejection (noise, unseen scribbles, Fashion-MNIST)...');
  const rngOodTest = mulberry32(99911);
  const oodNoiseX = new Float32Array(1000 * 4096);
  const oodScribbleX = new Float32Array(1000 * 4096);
  for (let i = 0; i < 1000; i++) {
    generateOodSample64('noise', rngOodTest, oodNoiseX, i * 4096);
    generateOodSample64('scribble', rngOodTest, oodScribbleX, i * 4096);
  }
  const fashion64 = new Float32Array(10000 * 4096);
  for (let i = 0; i < 10000; i++) upsample28To64(fashion28, i * 784, fashion64, i * 4096);

  const oodNoiseH = extractBackboneCache(baseW, oodNoiseX, 1000).H;
  const oodScribH = extractBackboneCache(baseW, oodScribbleX, 1000).H;
  const oodFashH = extractBackboneCache(baseW, fashion64, 10000).H;

  const getScores = (H: Float32Array, count: number) => {
    const maxProbDigits: number[] = [];
    const negEnergyDigits: number[] = [];
    const notOodProb: number[] = [];
    const logits = new Float64Array(11);
    for (let i = 0; i < count; i++) {
      const off = i * 64;
      let maxL = -Infinity;
      let maxDigitL = -Infinity;
      for (let k = 0; k < 11; k++) {
        let s = baseW.headb[k];
        const row = k * 64;
        for (let j = 0; j < 64; j++) s += H[off + j] * baseW.headW[row + j];
        logits[k] = s;
        if (s > maxL) maxL = s;
        if (k < 10 && s > maxDigitL) maxDigitL = s;
      }
      let sumAll = 0;
      for (let k = 0; k < 11; k++) sumAll += Math.exp(logits[k] - maxL);
      let sumDig = 0;
      for (let k = 0; k < 10; k++) sumDig += Math.exp(logits[k] - maxDigitL);
      const lseDig = maxDigitL + Math.log(sumDig);
      let bestDigP = 0;
      for (let k = 0; k < 10; k++) {
        const p = Math.exp(logits[k] - maxL) / sumAll;
        if (p > bestDigP) bestDigP = p;
      }
      const pOod = Math.exp(logits[10] - maxL) / sumAll;
      maxProbDigits.push(bestDigP);
      negEnergyDigits.push(lseDig);
      notOodProb.push(1 - pOod);
    }
    return { maxProbDigits, negEnergyDigits, notOodProb };
  };

  const sId = getScores(testCleanH, 10000);
  const sNoise = getScores(oodNoiseH, 1000);
  const sScrib = getScores(oodScribH, 1000);
  const sFash = getScores(oodFashH, 10000);

  const a8Detectors = [
    {
      method: 'MaxProb (0..9)',
      noise: computeAuroc(sId.maxProbDigits, sNoise.maxProbDigits),
      scribble: computeAuroc(sId.maxProbDigits, sScrib.maxProbDigits),
      fashion: computeAuroc(sId.maxProbDigits, sFash.maxProbDigits),
    },
    {
      method: 'Energy (0..9)',
      noise: computeAuroc(sId.negEnergyDigits, sNoise.negEnergyDigits),
      scribble: computeAuroc(sId.negEnergyDigits, sScrib.negEnergyDigits),
      fashion: computeAuroc(sId.negEnergyDigits, sFash.negEnergyDigits),
    },
    {
      method: 'Native Class-11 ("Not a digit")',
      noise: computeAuroc(sId.notOodProb, sNoise.notOodProb),
      scribble: computeAuroc(sId.notOodProb, sScrib.notOodProb),
      fashion: computeAuroc(sId.notOodProb, sFash.notOodProb),
    },
  ];
  for (const d of a8Detectors) {
    console.log(
      `  OOD [${d.method}] noise AUROC=${d.noise.auroc.toFixed(3)} (FPR@95=${(d.noise.fprAt95 * 100).toFixed(1)}%) | ` +
        `scribble AUROC=${d.scribble.auroc.toFixed(3)} (FPR@95=${(d.scribble.fprAt95 * 100).toFixed(1)}%) | ` +
        `fashion AUROC=${d.fashion.auroc.toFixed(3)} (FPR@95=${(d.fashion.fprAt95 * 100).toFixed(1)}%)`
    );
  }

  // Export weights files for live interactive Stand 2.0 states
  const weightsDir = path.join(root, 'public', 'weights');
  if (savedA1Narrow) fs.writeFileSync(path.join(weightsDir, 'v2_a1_narrow_head.json'), JSON.stringify(encodeCnnWeightsPayload(savedA1Narrow)));
  if (savedA2Narrow) fs.writeFileSync(path.join(weightsDir, 'v2_a2_narrow_full.json'), JSON.stringify(encodeCnnWeightsPayload(savedA2Narrow)));
  if (savedA5Narrow) fs.writeFileSync(path.join(weightsDir, 'v2_a5b_narrow_50.json'), JSON.stringify(encodeCnnWeightsPayload(savedA5Narrow)));
  if (savedCwsrNarrow) fs.writeFileSync(path.join(weightsDir, 'v2_cwsr_narrow.json'), JSON.stringify(encodeCnnWeightsPayload(savedCwsrNarrow)));
  if (savedCwsrRot45) fs.writeFileSync(path.join(weightsDir, 'v2_cwsr_rot45.json'), JSON.stringify(encodeCnnWeightsPayload(savedCwsrRot45)));
  fs.writeFileSync(path.join(weightsDir, 'v2_a6_rot90_proto.json'), JSON.stringify(encodeCnnWeightsPayload(a6W)));

  // Save Stand 2.0 results.json & public/results.json
  const resultsOut = {
    schemaVersion: '2.0',
    generatedAt: new Date().toISOString(),
    patientModel: {
      id: 'cnn-64-11',
      parameters: basePayload.architecture.parameterCount,
      testCleanAccuracy: baseCleanEval.accuracy,
      testCleanWilson95: baseCleanEval.wilson95,
    },
    runtime: {
      nodeVersion: process.version,
      cpuModel: os.cpus()[0]?.model ?? 'CPU',
      totalWallTimeSeconds: Number(((performance.now() - tStart) / 1000).toFixed(2)),
      peakRssBytes: process.memoryUsage().rss,
    },
    valTuning: {
      selectedA1Lr: bestA1Lr,
      selectedCwsr: bestCwsrCfg,
    },
    breakageCurves,
    classicRepair,
    sparseExpertA5,
    cwsrResults,
    a6Expand: {
      rot90_proto_16: {
        addedHidden: K_ADD,
        addedParameters: K_ADD * 512 + K_ADD + 11 * K_ADD,
        timeSec: Number(a6TimeSec.toFixed(3)),
        baselineRot90Acc: testFamCaches.rot90.baseEval.accuracy,
        family: stripEval(a6Rot90Ev),
        clean: stripEval(a6CleanEv),
      },
    },
    a8Ood: {
      calibrationSource: 'val_clean (95% TPR); unseen scribbles & Fashion-MNIST',
      detectors: a8Detectors,
    },
    checkpointHistory: baseCheckpoint.history,
  };

  fs.writeFileSync(path.join(root, 'results_v2.json'), JSON.stringify(resultsOut, null, 2));
  fs.writeFileSync(path.join(root, 'public', 'results_v2.json'), JSON.stringify(resultsOut, null, 2));
  console.log(`\nStand 2.0 experiments finished in ${resultsOut.runtime.totalWallTimeSeconds}s.`);
}

main();
