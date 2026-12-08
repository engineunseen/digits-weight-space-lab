import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import zlib from 'node:zlib';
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
  DISTORTION_FAMILIES_64,
  DistortionFamily64,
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
      const tmp = order[i]; order[i] = order[j]; order[j] = tmp;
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
  const {
    headW0, headb0, hiddenDim: D, numClasses: C,
    H_nom, nNom, H_rep, y_rep, nRep,
    nullKeepVarianceRatio, gamma, targetBoost, topK,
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
  if (topK !== null && topK < C * D) {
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

    for (let k = 0; k < C; k++) {
      const rowCols: number[] = [];
      for (let j = 0; j < D; j++) if (active[k * D + j]) rowCols.push(j);
      const sLen = rowCols.length;
      if (sLen === 0) continue;
      const Asub = new Float64Array(sLen * sLen);
      const bSub = new Float64Array(sLen);
      for (let a = 0; a < sLen; a++) {
        const ja = rowCols[a];
        Asub[a * sLen + a] = gamma;
        let rhs = 0;
        for (let m = 0; m < M; m++) rhs += dU_all[k * nRep + m] * PH[ja * M + m];
        bSub[a] = rhs;
        for (let b = a; b < sLen; b++) {
          const jb = rowCols[b];
          let s = 0;
          for (let m = 0; m < M; m++) s += PH[ja * M + m] * PH[jb * M + m];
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
  const thr95 = idSorted[thrIdx];
  let fp = 0;
  for (const s of oodScores) if (s >= thr95) fp++;
  const fprAt95 = fp / oodScores.length;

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
    for (let t = i; t <= j; t++) if (combined[t].isId) rankSum += avgRank;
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
  const partArg = process.argv.find((a) => a.startsWith('--part='))?.split('=')[1] ?? 'all';
  const runBench = partArg === 'all' || partArg === 'bench';
  const runRot90 = partArg === 'all' || partArg === 'rot90';
  const cachePath = path.join(root, 'experiment_v3', 'bench_cache_v3.json');

  console.log(`Loading Reference CNN 3.1 (v3_reference_cnn) + Naive Control (v2_baseline_cnn) + MNIST [part=${partArg}]...`);
  const refPayload = JSON.parse(
    fs.readFileSync(path.join(root, 'public', 'weights', 'v3_reference_cnn.json'), 'utf-8')
  ) as CnnWeightsPayload;
  const refW = decodeCnnWeightsPayload(refPayload);
  const refCheckpoint = JSON.parse(
    fs.readFileSync(path.join(root, 'train_v3', 'checkpoint_v3_reference.json'), 'utf-8')
  );

  const naivePayload = JSON.parse(
    fs.readFileSync(path.join(root, 'public', 'weights', 'v2_baseline_cnn.json'), 'utf-8')
  ) as CnnWeightsPayload;
  const naiveW = decodeCnnWeightsPayload(naivePayload);

  const trainAll28 = readIdxImages(path.join(rawDir, 'train-images-idx3-ubyte.gz'));
  const trainAllY = readIdxLabels(path.join(rawDir, 'train-labels-idx1-ubyte.gz'));
  const testClean28 = readIdxImages(path.join(rawDir, 't10k-images-idx3-ubyte.gz'));
  const testCleanY = readIdxLabels(path.join(rawDir, 't10k-labels-idx1-ubyte.gz'));
  const fashion28 = readIdxImages(path.join(rawDir, 'fashion-t10k-images-idx3-ubyte.gz'));

  // Exact deterministic 55k / 5k split (seed 42)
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
  const testCleanX = new Float32Array(10000 * 4096);
  for (let i = 0; i < 10000; i++) upsample28To64(testClean28, i * 784, testCleanX, i * 4096);

  const stripEval = (ev: ReturnType<typeof evaluateHead>) => {
    const { mask, ...rest } = ev;
    return rest;
  };

  const buildDistortedSet = (srcX: Float32Array, count: number, family: DistortionFamily64) => {
    const out = new Float32Array(count * 4096);
    for (let i = 0; i < count; i++) applyDistortion64(srcX, i * 4096, family, out, i * 4096);
    return out;
  };

  let naiveCurves: Record<string, any> = {};
  let refCurves: Record<string, any> = {};
  let oodDetectors: any[] = [];
  let refCleanH = extractBackboneCache(refW, testCleanX, 10000, false);
  let refCleanMask: Uint8Array | undefined;
  let narrowTestX: Float32Array = new Float32Array(0);
  let squashedTestX: Float32Array = new Float32Array(0);
  let rot45TestX: Float32Array = new Float32Array(0);
  let rot90TestX: Float32Array = new Float32Array(0);
  let rot90RefH: Float32Array = new Float32Array(0);
  let narrowRefH: Float32Array = new Float32Array(0);
  let squashedRefH: Float32Array = new Float32Array(0);
  let rot45RefH: Float32Array = new Float32Array(0);
  let rot90RefMask: Uint8Array | undefined;
  let rot90BaseEv: ReturnType<typeof evaluateHead> | null = null;

  const rngOodTest = mulberry32(99911);
  const oodNoiseX = new Float32Array(1000 * 4096);
  const oodScribbleX = new Float32Array(1000 * 4096);
  const oodBlindScribbleX = new Float32Array(1000 * 4096);
  for (let i = 0; i < 1000; i++) {
    generateOodSample64('noise', rngOodTest, oodNoiseX, i * 4096);
    generateOodSample64('scribble', rngOodTest, oodScribbleX, i * 4096);
    generateOodSample64('blind_scribble', rngOodTest, oodBlindScribbleX, i * 4096);
  }

  const scoreModelOod = (w: DecodedCnnWeights, x: Float32Array, count: number, precomputedH?: Float32Array) => {
    const H = precomputedH ?? extractBackboneCache(w, x, count).H;
    const maxProbDigits: number[] = [];
    const negEnergyDigits: number[] = [];
    const notOodProb: number[] = [];
    let top1OodHits = 0;
    const logits = new Float64Array(w.numClasses);
    for (let i = 0; i < count; i++) {
      const off = i * w.hiddenDim;
      let maxL = -Infinity;
      let maxDigitL = -Infinity;
      let pred = 0;
      for (let k = 0; k < w.numClasses; k++) {
        let s = w.headb[k];
        const row = k * w.hiddenDim;
        for (let j = 0; j < w.hiddenDim; j++) s += H[off + j] * w.headW[row + j];
        logits[k] = s;
        if (s > maxL) { maxL = s; pred = k; }
        if (k < 10 && s > maxDigitL) maxDigitL = s;
      }
      if (pred === CNN_OOD_CLASS) top1OodHits++;
      let sumAll = 0;
      for (let k = 0; k < w.numClasses; k++) sumAll += Math.exp(logits[k] - maxL);
      let sumDig = 0;
      for (let k = 0; k < 10; k++) sumDig += Math.exp(logits[k] - maxDigitL);
      const lseDig = maxDigitL + Math.log(sumDig);
      let bestDigP = 0;
      for (let k = 0; k < 10; k++) {
        const p = Math.exp(logits[k] - maxL) / sumAll;
        if (p > bestDigP) bestDigP = p;
      }
      const pOod = Math.exp(logits[CNN_OOD_CLASS] - maxL) / sumAll;
      maxProbDigits.push(bestDigP);
      negEnergyDigits.push(lseDig);
      notOodProb.push(1 - pOod);
    }
    return { maxProbDigits, negEnergyDigits, notOodProb, top1OodRate: top1OodHits / count };
  };

  if (runBench) {
    // =====================================================================
    // 1. MULTI-DOMAIN BENCHMARK: Reference CNN 3.1 vs Naive Control (n=10,000 each)
    // =====================================================================
    console.log('\n[1] Benchmarking Base CNN 3.1 vs Naive Control across all 9 digit families (n=10,000)...');
    const naiveCleanH = extractBackboneCache(naiveW, testCleanX, 10000).H;
    const naiveCleanEv = evaluateHead(naiveW.headW, naiveW.headb, naiveW.hiddenDim, 11, naiveCleanH, testCleanY, 10000, undefined, true);
    const refCleanEv = evaluateHead(refW.headW, refW.headb, refW.hiddenDim, 11, refCleanH.H, testCleanY, 10000, naiveCleanEv.mask, true);
    refCleanMask = refCleanEv.mask;
    naiveCurves.clean = stripEval(naiveCleanEv);
    refCurves.clean = stripEval(refCleanEv);
    console.log(`  clean    : Naive ${(naiveCleanEv.accuracy * 100).toFixed(2)}% -> Ref3 ${(refCleanEv.accuracy * 100).toFixed(2)}%`);

    for (const fam of DISTORTION_FAMILIES_64) {
      const famX = buildDistortedSet(testCleanX, 10000, fam);
      const nH = extractBackboneCache(naiveW, famX, 10000).H;
      const rH = extractBackboneCache(refW, famX, 10000).H;
      const nEv = evaluateHead(naiveW.headW, naiveW.headb, naiveW.hiddenDim, 11, nH, testCleanY, 10000, undefined, true);
      const rEv = evaluateHead(refW.headW, refW.headb, refW.hiddenDim, 11, rH, testCleanY, 10000, nEv.mask, fam === 'rot90');
      naiveCurves[fam] = stripEval(nEv);
      refCurves[fam] = stripEval(rEv);
      if (fam === 'narrow') { narrowTestX = famX; narrowRefH = rH; }
      if (fam === 'squashed') { squashedTestX = famX; squashedRefH = rH; }
      if (fam === 'rot45') { rot45TestX = famX; rot45RefH = rH; }
      if (fam === 'rot90') {
        rot90TestX = famX;
        rot90RefH = rH;
        rot90RefMask = rEv.mask;
        rot90BaseEv = rEv;
      }
      console.log(
        `  ${fam.padEnd(8)} : Naive ${(nEv.accuracy * 100).toFixed(2)}% -> Ref3 ${(rEv.accuracy * 100).toFixed(2)}% (+${rEv.flipsFixed}/-${rEv.flipsBroken})`
      );
    }

    // =====================================================================
    // 2. OOD / "OUT OF RANGE" REJECTION BENCHMARK (Noise, Scribbles, Blind Scribbles, Fashion-MNIST)
    // =====================================================================
    console.log('\n[2] Evaluating Class-10 OOD Rejection (Noise, Scribble, Blind Spirograph/Scribble, Fashion-MNIST)...');
    const fashion64 = new Float32Array(10000 * 4096);
    for (let i = 0; i < 10000; i++) upsample28To64(fashion28, i * 784, fashion64, i * 4096);

    const sIdNaive = scoreModelOod(naiveW, testCleanX, 10000, naiveCleanH);
    const sBlindNaive = scoreModelOod(naiveW, oodBlindScribbleX, 1000);
    const sScribNaive = scoreModelOod(naiveW, oodScribbleX, 1000);

    const sIdRef = scoreModelOod(refW, testCleanX, 10000, refCleanH.H);
    const sNoiseRef = scoreModelOod(refW, oodNoiseX, 1000);
    const sScribRef = scoreModelOod(refW, oodScribbleX, 1000);
    const sBlindRef = scoreModelOod(refW, oodBlindScribbleX, 1000);
    const sFashRef = scoreModelOod(refW, fashion64, 10000);

    oodDetectors = [
      {
        method: 'Naive Control: Class-11 Top-1 / AUROC',
        noise: computeAuroc(sIdNaive.notOodProb, scoreModelOod(naiveW, oodNoiseX, 1000).notOodProb),
        scribble: computeAuroc(sIdNaive.notOodProb, sScribNaive.notOodProb),
        blindScribble: computeAuroc(sIdNaive.notOodProb, sBlindNaive.notOodProb),
        fashion: computeAuroc(sIdNaive.notOodProb, scoreModelOod(naiveW, fashion64, 10000).notOodProb),
        top1Rejection: {
          scribble: sScribNaive.top1OodRate,
          blindScribble: sBlindNaive.top1OodRate,
        },
      },
      {
        method: 'Base CNN 3.1 MaxProb (0..9)',
        noise: computeAuroc(sIdRef.maxProbDigits, sNoiseRef.maxProbDigits),
        scribble: computeAuroc(sIdRef.maxProbDigits, sScribRef.maxProbDigits),
        blindScribble: computeAuroc(sIdRef.maxProbDigits, sBlindRef.maxProbDigits),
        fashion: computeAuroc(sIdRef.maxProbDigits, sFashRef.maxProbDigits),
      },
      {
        method: 'Base CNN 3.1 Energy (0..9)',
        noise: computeAuroc(sIdRef.negEnergyDigits, sNoiseRef.negEnergyDigits),
        scribble: computeAuroc(sIdRef.negEnergyDigits, sScribRef.negEnergyDigits),
        blindScribble: computeAuroc(sIdRef.negEnergyDigits, sBlindRef.negEnergyDigits),
        fashion: computeAuroc(sIdRef.negEnergyDigits, sFashRef.negEnergyDigits),
      },
      {
        method: 'Base CNN 3.1 Native Class-11 ("Out of range")',
        noise: computeAuroc(sIdRef.notOodProb, sNoiseRef.notOodProb),
        scribble: computeAuroc(sIdRef.notOodProb, sScribRef.notOodProb),
        blindScribble: computeAuroc(sIdRef.notOodProb, sBlindRef.notOodProb),
        fashion: computeAuroc(sIdRef.notOodProb, sFashRef.notOodProb),
        top1Rejection: {
          noise: sNoiseRef.top1OodRate,
          scribble: sScribRef.top1OodRate,
          blindScribble: sBlindRef.top1OodRate,
          fashion: sFashRef.top1OodRate,
        },
      },
    ];
    console.log(
      `  Naive Top-1 scribble reject: scrib=${(sScribNaive.top1OodRate * 100).toFixed(1)}%, blind=${(sBlindNaive.top1OodRate * 100).toFixed(1)}%`
    );
    console.log(
      `  Ref3  Top-1 OOD reject     : noise=${(sNoiseRef.top1OodRate * 100).toFixed(1)}%, scrib=${(sScribRef.top1OodRate * 100).toFixed(1)}%, blind=${(sBlindRef.top1OodRate * 100).toFixed(1)}%, fashion=${(sFashRef.top1OodRate * 100).toFixed(1)}%`
    );

    fs.writeFileSync(
      cachePath,
      JSON.stringify({
        naiveCurves,
        refCurves,
        oodDetectors,
        refCleanMask: Array.from(refCleanMask!),
        rot90RefMask: Array.from(rot90RefMask!),
        rot90BaseEv: stripEval(rot90BaseEv!),
      })
    );
    console.log(`  Cached Section 1+2 benchmark to ${cachePath} (${((performance.now() - tStart) / 1000).toFixed(1)}s).`);
    if (!runRot90) return;
  } else {
    if (!fs.existsSync(cachePath)) {
      throw new Error(`Missing ${cachePath}; run --part=bench first.`);
    }
    console.log('\n[1-2] Loading cached benchmark results & computing Base CNN hidden representations...');
    const cached = JSON.parse(fs.readFileSync(cachePath, 'utf-8'));
    naiveCurves = cached.naiveCurves;
    refCurves = cached.refCurves;
    oodDetectors = cached.oodDetectors;
    refCleanMask = new Uint8Array(cached.refCleanMask);
    rot90RefMask = new Uint8Array(cached.rot90RefMask);
    rot90BaseEv = cached.rot90BaseEv;
    narrowTestX = buildDistortedSet(testCleanX, 10000, 'narrow');
    narrowRefH = extractBackboneCache(refW, narrowTestX, 10000).H;
    squashedTestX = buildDistortedSet(testCleanX, 10000, 'squashed');
    squashedRefH = extractBackboneCache(refW, squashedTestX, 10000).H;
    rot45TestX = buildDistortedSet(testCleanX, 10000, 'rot45');
    rot45RefH = extractBackboneCache(refW, rot45TestX, 10000).H;
    rot90TestX = buildDistortedSet(testCleanX, 10000, 'rot90');
    rot90RefH = extractBackboneCache(refW, rot90TestX, 10000).H;
  }

  // =====================================================================
  // 3. EXTREME SHIFT CHALLENGE: 90-DEGREE SIDEWAYS DIGITS (rot90) ON TOP OF REF 3.1
  //    Using multi-domain nominal covariance/replay so NO existing capability is broken!
  // =====================================================================
  console.log('\n[3] Running extreme rot90 challenge (CWSR Eq.6 + A6 +16 + A1/A2/A5b) preserving Ref 3.1...');

  // Build multi-domain nominal replay (clean + augmented narrow/squashed/rot45 + scribbles/noise)
  const rngReplay = mulberry32(0);
  const rOrder = new Int32Array(55000);
  for (let i = 0; i < 55000; i++) rOrder[i] = i;
  for (let i = 54999; i > 0; i--) {
    const j = Math.floor(rngReplay() * (i + 1));
    const tmp = rOrder[i]; rOrder[i] = rOrder[j]; rOrder[j] = tmp;
  }
  const replayUsed = new Set<number>();
  const REPLAY_DIGITS = 1500;
  const REPLAY_OOD = 350;
  const replayTotal = REPLAY_DIGITS + REPLAY_OOD;
  const replayX = new Float32Array(replayTotal * 4096);
  const replayY = new Uint8Array(replayTotal);
  const scratchA = new Float32Array(4096);
  const scratchB = new Float32Array(4096);

  for (let i = 0; i < REPLAY_DIGITS; i++) {
    const idx = train55k[rOrder[i]];
    replayUsed.add(idx);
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
  const replayCache = extractBackboneCache(refW, replayX, replayTotal, true);
  const nonReplayTrain = Array.from(train55k).filter((idx) => !replayUsed.has(idx));

  // R_rot90 repair set (n = 1,000 unseen rotated 90 deg digits)
  const rngRotR = mulberry32(77090);
  const rPool = new Int32Array(nonReplayTrain);
  for (let i = rPool.length - 1; i > 0; i--) {
    const j = Math.floor(rngRotR() * (i + 1));
    const tmp = rPool[i]; rPool[i] = rPool[j]; rPool[j] = tmp;
  }
  const repRot90X = new Float32Array(1000 * 4096);
  const repRot90Y = new Uint8Array(1000);
  const tmpRotClean = new Float32Array(4096);
  for (let i = 0; i < 1000; i++) {
    const idx = rPool[i];
    upsample28To64(trainAll28, idx * 784, tmpRotClean, 0);
    applyDistortion64(tmpRotClean, 0, 'rot90', repRot90X, i * 4096);
    repRot90Y[i] = trainAllY[idx];
  }
  const repRot90Cache = extractBackboneCache(refW, repRot90X, 1000, true);

  // Val rot90 (held-out val5k) for fair hyperparameter selection
  const valRot90X = buildDistortedSet(valCleanX, 5000, 'rot90');
  const valRot90H = extractBackboneCache(refW, valRot90X, 5000).H;
  const valCleanH = extractBackboneCache(refW, valCleanX, 5000).H;

  // Tune A1 lr + CWSR hyperparams strictly on val
  const combCount = 1000 + replayTotal;
  const combH = new Float32Array(combCount * refW.hiddenDim);
  combH.set(repRot90Cache.H, 0);
  combH.set(replayCache.H, 1000 * refW.hiddenDim);
  const combY = new Uint8Array(combCount);
  combY.set(repRot90Y, 0);
  combY.set(replayY, 1000);

  let bestA1Lr = 0.015;
  let bestA1Score = -Infinity;
  for (const lr of [0.005, 0.01, 0.02, 0.04]) {
    const trained = trainHeadAdam({
      baseHeadW: refW.headW,
      baseHeadb: refW.headb,
      hiddenDim: refW.hiddenDim,
      numClasses: refW.numClasses,
      H: combH,
      y: combY,
      count: combCount,
      epochs: 25,
      lr,
      seed: 101,
    });
    const vr = evaluateHead(trained.headW, trained.headb, refW.hiddenDim, 11, valRot90H, valCleanY, 5000);
    const vc = evaluateHead(trained.headW, trained.headb, refW.hiddenDim, 11, valCleanH, valCleanY, 5000);
    const score = vr.accuracy + 0.8 * vc.accuracy;
    if (score > bestA1Score) { bestA1Score = score; bestA1Lr = lr; }
  }

  const valCleanBaseAcc = evaluateHead(refW.headW, refW.headb, refW.hiddenDim, 11, valCleanH, valCleanY, 5000).accuracy;
  let bestCwsrCfg = { ratio: 0.90, gamma: 150, boost: 2.0, score: -Infinity };
  for (const ratio of [0.85, 0.90, 0.95]) {
    for (const gamma of [50, 150, 400, 800]) {
      for (const boost of [2.0, 4.0]) {
        const res = applyCwsrCnnPatch({
          headW0: refW.headW,
          headb0: refW.headb,
          hiddenDim: refW.hiddenDim,
          numClasses: refW.numClasses,
          H_nom: replayCache.H,
          nNom: replayTotal,
          H_rep: repRot90Cache.H,
          y_rep: repRot90Y,
          nRep: 1000,
          nullKeepVarianceRatio: ratio,
          gamma,
          targetBoost: boost,
          topK: null,
        });
        const vr = evaluateHead(res.headW_new, res.headb_new, refW.hiddenDim, 11, valRot90H, valCleanY, 5000);
        const vc = evaluateHead(res.headW_new, res.headb_new, refW.hiddenDim, 11, valCleanH, valCleanY, 5000);
        const minClean = valCleanBaseAcc - 0.015;
        const score = vc.accuracy >= minClean ? vr.accuracy + 0.5 * vc.accuracy : vr.accuracy - 3.0 * (minClean - vc.accuracy);
        if (score > bestCwsrCfg.score) bestCwsrCfg = { ratio, gamma, boost, score };
      }
    }
  }
  console.log(`  Val-tuned on rot90 -> A1 lr=${bestA1Lr}, CWSR=${JSON.stringify(bestCwsrCfg)}`);

  // A1 Head-only (1,067 params)
  const tA1 = performance.now();
  const a1Head = trainHeadAdam({
    baseHeadW: refW.headW,
    baseHeadb: refW.headb,
    hiddenDim: refW.hiddenDim,
    numClasses: 11,
    H: combH,
    y: combY,
    count: combCount,
    epochs: 25,
    lr: bestA1Lr,
    seed: 202,
  });
  const a1TimeSec = (performance.now() - tA1) / 1000;
  const a1RotEv = evaluateHead(a1Head.headW, a1Head.headb, refW.hiddenDim, 11, rot90RefH, testCleanY, 10000, rot90RefMask);
  const a1CleanEv = evaluateHead(a1Head.headW, a1Head.headb, refW.hiddenDim, 11, refCleanH.H, testCleanY, 10000, refCleanMask);

  // A2 Full CNN fine-tune
  const tA2 = performance.now();
  const a2W = cloneCnnWeights(refW, 'a2_rot90_full');
  const combX = new Float32Array(combCount * 4096);
  combX.set(repRot90X, 0);
  combX.set(replayX, 1000 * 4096);
  const scTrain = createCnnTrainScratch(refW.hiddenDim, 11, refW.c1Channels, refW.c2Channels, refW.c3Channels);
  const gBuf = createCnnGradBuffers(refW.hiddenDim, 11, refW.c1Channels, refW.c2Channels, refW.c3Channels);
  const optA2 = new CnnAdamOptimizer(refW.hiddenDim, 11, refW.c1Channels, refW.c2Channels, refW.c3Channels);
  const rngA2 = mulberry32(303);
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
      optA2.apply(a2W, gBuf, end - start, 0.0007, 1e-4, false);
    }
  }
  const a2TimeSec = (performance.now() - tA2) / 1000;
  const a2RotH = extractBackboneCache(a2W, rot90TestX, 10000).H;
  const a2CleanH = extractBackboneCache(a2W, testCleanX, 10000).H;
  const a2RotEv = evaluateHead(a2W.headW, a2W.headb, a2W.hiddenDim, 11, a2RotH, testCleanY, 10000, rot90RefMask);
  const a2CleanEv = evaluateHead(a2W.headW, a2W.headb, a2W.hiddenDim, 11, a2CleanH, testCleanY, 10000, refCleanMask);
  const a2NarrowH = extractBackboneCache(a2W, narrowTestX, 10000).H;
  const a2NarrowEv = evaluateHead(a2W.headW, a2W.headb, a2W.hiddenDim, 11, a2NarrowH, testCleanY, 10000);
  const a2SquashedH = extractBackboneCache(a2W, squashedTestX, 10000).H;
  const a2SquashedEv = evaluateHead(a2W.headW, a2W.headb, a2W.hiddenDim, 11, a2SquashedH, testCleanY, 10000);
  const a2Rot45H = extractBackboneCache(a2W, rot45TestX, 10000).H;
  const a2Rot45Ev = evaluateHead(a2W.headW, a2W.headb, a2W.hiddenDim, 11, a2Rot45H, testCleanY, 10000);
  const a2ScribbleRate = scoreModelOod(a2W, oodBlindScribbleX, 1000).top1OodRate;

  // A5b Sparse 50 weights
  const tA5 = performance.now();
  const H_DIM = refW.hiddenDim;
  const gAccum = new Float64Array(11 * H_DIM);
  const logitsTmp = new Float64Array(11);
  const probsTmp = new Float64Array(11);
  for (let n = 0; n < 1000; n++) {
    const hOff = n * H_DIM;
    let maxL = -Infinity;
    for (let k = 0; k < 11; k++) {
      let s = refW.headb[k];
      for (let j = 0; j < H_DIM; j++) s += repRot90Cache.H[hOff + j] * refW.headW[k * H_DIM + j];
      logitsTmp[k] = s;
      if (s > maxL) maxL = s;
    }
    let sumE = 0;
    for (let k = 0; k < 11; k++) { const e = Math.exp(logitsTmp[k] - maxL); probsTmp[k] = e; sumE += e; }
    const label = repRot90Y[n];
    for (let k = 0; k < 11; k++) {
      const dl = probsTmp[k] / sumE - (k === label ? 1 : 0);
      for (let j = 0; j < H_DIM; j++) gAccum[k * H_DIM + j] += Math.abs(dl * repRot90Cache.H[hOff + j]);
    }
  }
  const top50Idx = Array.from({ length: 11 * H_DIM }, (_, i) => i).sort((a, b) => gAccum[b] - gAccum[a]).slice(0, 50);
  const maskW50 = new Uint8Array(11 * H_DIM);
  for (const idx of top50Idx) maskW50[idx] = 1;
  const maskB0 = new Uint8Array(11);
  const a5Head = trainHeadAdam({
    baseHeadW: refW.headW,
    baseHeadb: refW.headb,
    hiddenDim: H_DIM,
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
  const a5RotEv = evaluateHead(a5Head.headW, a5Head.headb, H_DIM, 11, rot90RefH, testCleanY, 10000, rot90RefMask);
  const a5CleanEv = evaluateHead(a5Head.headW, a5Head.headb, H_DIM, 11, refCleanH.H, testCleanY, 10000, refCleanMask);

  // CWSR Eq. 6 (rot90, 0 epochs) + CWSR Top-50
  const cwsrTop50 = applyCwsrCnnPatch({
    headW0: refW.headW,
    headb0: refW.headb,
    hiddenDim: H_DIM,
    numClasses: 11,
    H_nom: replayCache.H,
    nNom: replayTotal,
    H_rep: repRot90Cache.H,
    y_rep: repRot90Y,
    nRep: 1000,
    nullKeepVarianceRatio: bestCwsrCfg.ratio,
    gamma: bestCwsrCfg.gamma,
    targetBoost: bestCwsrCfg.boost,
    topK: 50,
  });
  const cwsrEq6 = applyCwsrCnnPatch({
    headW0: refW.headW,
    headb0: refW.headb,
    hiddenDim: H_DIM,
    numClasses: 11,
    H_nom: replayCache.H,
    nNom: replayTotal,
    H_rep: repRot90Cache.H,
    y_rep: repRot90Y,
    nRep: 1000,
    nullKeepVarianceRatio: bestCwsrCfg.ratio,
    gamma: bestCwsrCfg.gamma,
    targetBoost: bestCwsrCfg.boost,
    topK: null,
  });
  const cwsr50RotEv = evaluateHead(cwsrTop50.headW_new, cwsrTop50.headb_new, H_DIM, 11, rot90RefH, testCleanY, 10000, rot90RefMask);
  const cwsr50CleanEv = evaluateHead(cwsrTop50.headW_new, cwsrTop50.headb_new, H_DIM, 11, refCleanH.H, testCleanY, 10000, refCleanMask);
  const cwsr6RotEv = evaluateHead(cwsrEq6.headW_new, cwsrEq6.headb_new, H_DIM, 11, rot90RefH, testCleanY, 10000, rot90RefMask);
  const cwsr6CleanEv = evaluateHead(cwsrEq6.headW_new, cwsrEq6.headb_new, H_DIM, 11, refCleanH.H, testCleanY, 10000, refCleanMask);

  const cwsrRotW = cloneCnnWeights(refW, 'cwsr_rot90');
  cwsrRotW.headW = cwsrEq6.headW_new;
  cwsrRotW.headb = cwsrEq6.headb_new;

  // Verify CWSR preserves narrow, squashed, rot45, and blind_scribble
  const cwsrNarrowEv = evaluateHead(cwsrEq6.headW_new, cwsrEq6.headb_new, H_DIM, 11, narrowRefH, testCleanY, 10000);
  const cwsrSquashedEv = evaluateHead(cwsrEq6.headW_new, cwsrEq6.headb_new, H_DIM, 11, squashedRefH, testCleanY, 10000);
  const cwsrRot45Ev = evaluateHead(cwsrEq6.headW_new, cwsrEq6.headb_new, H_DIM, 11, rot45RefH, testCleanY, 10000);
  const cwsrScribbleRate = scoreModelOod(cwsrRotW, oodBlindScribbleX, 1000).top1OodRate;

  // A6 Hidden Layer Expansion (+16 prototype neurons: 96 -> 112) on rot90 + multi-domain replay
  const tA6 = performance.now();
  const K_ADD = 16;
  const H_NEW = H_DIM + K_ADD;
  const POOLED = refW.pooledDim; // 768
  const a6W = cloneCnnWeights(refW, 'a6_rot90');
  a6W.hiddenDim = H_NEW;
  a6W.fc1W = new Float32Array(H_NEW * POOLED);
  a6W.fc1W.set(refW.fc1W, 0);
  a6W.fc1b = new Float32Array(H_NEW);
  a6W.fc1b.set(refW.fc1b, 0);
  a6W.headW = new Float32Array(11 * H_NEW);
  a6W.headb = new Float32Array(refW.headb);
  for (let k = 0; k < 11; k++) {
    a6W.headW.set(refW.headW.subarray(k * H_DIM, (k + 1) * H_DIM), k * H_NEW);
  }

  const wrongSums = Array.from({ length: 10 }, () => new Float64Array(POOLED));
  const wrongCnts = new Int32Array(10);
  const rightSums = Array.from({ length: 10 }, () => new Float64Array(POOLED));
  const rightCnts = new Int32Array(10);
  for (let n = 0; n < 1000; n++) {
    const hOff = n * H_DIM;
    let maxL = -Infinity;
    let pred = 0;
    for (let k = 0; k < 11; k++) {
      let s = refW.headb[k];
      for (let j = 0; j < H_DIM; j++) s += repRot90Cache.H[hOff + j] * refW.headW[k * H_DIM + j];
      if (s > maxL) { maxL = s; pred = k; }
    }
    const label = repRot90Y[n];
    const pOff = n * POOLED;
    if (pred === label) {
      rightCnts[label]++;
      for (let i = 0; i < POOLED; i++) rightSums[label][i] += repRot90Cache.P![pOff + i];
    } else {
      wrongCnts[label]++;
      for (let i = 0; i < POOLED; i++) wrongSums[label][i] += repRot90Cache.P![pOff + i];
    }
  }
  const rngProto = mulberry32(616);
  for (let m = 0; m < K_ADD; m++) {
    const c = m % 10;
    const row = (H_DIM + m) * POOLED;
    let norm2 = 0;
    for (let i = 0; i < POOLED; i++) {
      const mw = wrongCnts[c] > 0 ? wrongSums[c][i] / wrongCnts[c] : 0;
      const mc = rightCnts[c] > 0 ? rightSums[c][i] / rightCnts[c] : 0;
      const v = mw - mc + (rngProto() - 0.5) * 0.05;
      a6W.fc1W[row + i] = v;
      norm2 += v * v;
    }
    const invN = 1 / Math.max(1e-6, Math.sqrt(norm2));
    for (let i = 0; i < POOLED; i++) a6W.fc1W[row + i] *= invN;
    a6W.fc1b[H_DIM + m] = 0;
  }

  const combP = new Float32Array(combCount * POOLED);
  combP.set(repRot90Cache.P!, 0);
  combP.set(replayCache.P!, 1000 * POOLED);
  const mFcNew = new Float32Array(K_ADD * POOLED);
  const vFcNew = new Float32Array(K_ADD * POOLED);
  const mFcB = new Float32Array(K_ADD);
  const vFcB = new Float32Array(K_ADD);
  const mHeadA6 = new Float32Array(11 * H_NEW);
  const vHeadA6 = new Float32Array(11 * H_NEW);
  const gFcNew = new Float32Array(K_ADD * POOLED);
  const gFcB = new Float32Array(K_ADD);
  const gHeadA6 = new Float32Array(11 * H_NEW);

  const orderA6 = new Int32Array(combCount);
  for (let i = 0; i < combCount; i++) orderA6[i] = i;
  const hFullTmp = new Float32Array(H_NEW);
  const dhTmp = new Float32Array(H_NEW);
  const lA6 = new Float64Array(11);
  const pA6 = new Float64Array(11);
  let a6Step = 0;

  for (let ep = 0; ep < 30; ep++) {
    for (let i = combCount - 1; i > 0; i--) {
      const j = Math.floor(rngProto() * (i + 1));
      const tmp = orderA6[i]; orderA6[i] = orderA6[j]; orderA6[j] = tmp;
    }
    for (let start = 0; start < combCount; start += 64) {
      const end = Math.min(combCount, start + 64);
      const bLen = end - start;
      gFcNew.fill(0);
      gFcB.fill(0);
      gHeadA6.fill(0);
      for (let b = start; b < end; b++) {
        const idx = orderA6[b];
        hFullTmp.set(combH.subarray(idx * H_DIM, (idx + 1) * H_DIM), 0);
        const pOff = idx * POOLED;
        for (let m = 0; m < K_ADD; m++) {
          let s = a6W.fc1b[H_DIM + m];
          const row = (H_DIM + m) * POOLED;
          for (let i = 0; i < POOLED; i++) s += combP[pOff + i] * a6W.fc1W[row + i];
          hFullTmp[H_DIM + m] = s > 0 ? s : 0;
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
        const label = combY[idx];
        for (let k = 0; k < 11; k++) {
          const dl = pA6[k] / sumE - (k === label ? 1 : 0);
          const row = k * H_NEW;
          for (let j = H_DIM; j < H_NEW; j++) {
            gHeadA6[row + j] += dl * hFullTmp[j];
            dhTmp[j] += dl * a6W.headW[row + j];
          }
        }
        for (let m = 0; m < K_ADD; m++) {
          if (hFullTmp[H_DIM + m] <= 0) continue;
          const d = dhTmp[H_DIM + m];
          gFcB[m] += d;
          const gRow = m * POOLED;
          for (let i = 0; i < POOLED; i++) gFcNew[gRow + i] += d * combP[pOff + i];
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
        a6W.fc1b[H_DIM + m] -= lrA6 * ((mFcB[m] / bc1) / (Math.sqrt(vFcB[m] / bc2) + 1e-8));
        const baseRow = (H_DIM + m) * POOLED;
        const gRow = m * POOLED;
        for (let i = 0; i < POOLED; i++) {
          const gi = gFcNew[gRow + i] * invB + 1e-4 * a6W.fc1W[baseRow + i];
          mFcNew[gRow + i] = 0.9 * mFcNew[gRow + i] + 0.1 * gi;
          vFcNew[gRow + i] = 0.999 * vFcNew[gRow + i] + 0.001 * gi * gi;
          a6W.fc1W[baseRow + i] -= lrA6 * ((mFcNew[gRow + i] / bc1) / (Math.sqrt(vFcNew[gRow + i] / bc2) + 1e-8));
        }
      }
      for (let k = 0; k < 11; k++) {
        const row = k * H_NEW;
        for (let j = H_DIM; j < H_NEW; j++) {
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
  const a6RotH = extractBackboneCache(a6W, rot90TestX, 10000).H;
  const a6CleanH = extractBackboneCache(a6W, testCleanX, 10000).H;
  const a6RotEv = evaluateHead(a6W.headW, a6W.headb, H_NEW, 11, a6RotH, testCleanY, 10000, rot90RefMask);
  const a6CleanEv = evaluateHead(a6W.headW, a6W.headb, H_NEW, 11, a6CleanH, testCleanY, 10000, refCleanMask);
  const a6NarrowH = extractBackboneCache(a6W, narrowTestX, 10000).H;
  const a6NarrowEv = evaluateHead(a6W.headW, a6W.headb, H_NEW, 11, a6NarrowH, testCleanY, 10000);
  const a6SquashedH = extractBackboneCache(a6W, squashedTestX, 10000).H;
  const a6SquashedEv = evaluateHead(a6W.headW, a6W.headb, H_NEW, 11, a6SquashedH, testCleanY, 10000);
  const a6Rot45H = extractBackboneCache(a6W, rot45TestX, 10000).H;
  const a6Rot45Ev = evaluateHead(a6W.headW, a6W.headb, H_NEW, 11, a6Rot45H, testCleanY, 10000);
  const a6ScribbleRate = scoreModelOod(a6W, oodBlindScribbleX, 1000).top1OodRate;

  console.log(
    `  rot90 challenge summary: Ref3=${(rot90BaseEv!.accuracy * 100).toFixed(2)}% | ` +
      `A1=${(a1RotEv.accuracy * 100).toFixed(2)}% (cl=${(a1CleanEv.accuracy * 100).toFixed(2)}%) | ` +
      `A2=${(a2RotEv.accuracy * 100).toFixed(2)}% (cl=${(a2CleanEv.accuracy * 100).toFixed(2)}%) | ` +
      `A5b=${(a5RotEv.accuracy * 100).toFixed(2)}% | ` +
      `CWSR-Eq6=${(cwsr6RotEv.accuracy * 100).toFixed(2)}% (cl=${(cwsr6CleanEv.accuracy * 100).toFixed(2)}%, blindOOD=${(cwsrScribbleRate * 100).toFixed(1)}%, ${cwsrEq6.timeMs}ms) | ` +
      `A6+16=${(a6RotEv.accuracy * 100).toFixed(2)}% (cl=${(a6CleanEv.accuracy * 100).toFixed(2)}%, blindOOD=${(a6ScribbleRate * 100).toFixed(1)}%, ${a6TimeSec.toFixed(2)}s)`
  );

  // Export Stand 3.1 live weights (Model 2: A2 SGD, Model 3: CWSR Eq.6, Model 4: A6 +16)
  const weightsDir = path.join(root, 'public', 'weights');
  fs.writeFileSync(path.join(weightsDir, 'v3_a2_rot90.json'), JSON.stringify(encodeCnnWeightsPayload(a2W)));
  fs.writeFileSync(path.join(weightsDir, 'v3_cwsr_rot90.json'), JSON.stringify(encodeCnnWeightsPayload(cwsrRotW)));
  fs.writeFileSync(path.join(weightsDir, 'v3_a6_rot90.json'), JSON.stringify(encodeCnnWeightsPayload(a6W)));

  const resultsOut = {
    schemaVersion: '3.1',
    generatedAt: new Date().toISOString(),
    patientModel: {
      id: 'cnn-64-11-ref3',
      architecture: '16->32->48->96->11',
      parameters: refPayload.architecture.parameterCount,
      testCleanAccuracy: refCurves.clean.accuracy,
      testCleanWilson95: refCurves.clean.wilson95,
    },
    naiveControlModel: {
      id: 'cnn-64-11-naive',
      architecture: '12->24->32->64->11',
      parameters: naivePayload.architecture.parameterCount,
      testCleanAccuracy: naiveCurves.clean.accuracy,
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
    naiveControlCurves: naiveCurves,
    referenceCurves: refCurves,
    rot90Challenge: {
      baselineRot90Acc: rot90BaseEv!.accuracy,
      A1: { changedWeights: refW.headW.length + refW.headb.length, timeSec: Number(a1TimeSec.toFixed(3)), family: stripEval(a1RotEv), clean: stripEval(a1CleanEv) },
      A2: {
        changedWeights: refPayload.architecture.parameterCount,
        timeSec: Number(a2TimeSec.toFixed(3)),
        family: stripEval(a2RotEv),
        clean: stripEval(a2CleanEv),
        narrowAccuracy: a2NarrowEv.accuracy,
        squashedAccuracy: a2SquashedEv.accuracy,
        rot45Accuracy: a2Rot45Ev.accuracy,
        blindScribbleRejectRate: a2ScribbleRate,
      },
      A5b: { budget: 50, changedWeights: 50, timeSec: Number(a5TimeSec.toFixed(3)), family: stripEval(a5RotEv), clean: stripEval(a5CleanEv) },
      cwsrTop50: {
        changedWeights: cwsrTop50.changedWeights,
        rPrin: cwsrTop50.rPrin,
        timeMs: cwsrTop50.timeMs,
        family: stripEval(cwsr50RotEv),
        clean: stripEval(cwsr50CleanEv),
      },
      cwsrFullEq6: {
        changedWeights: cwsrEq6.changedWeights,
        rPrin: cwsrEq6.rPrin,
        timeMs: cwsrEq6.timeMs,
        family: stripEval(cwsr6RotEv),
        clean: stripEval(cwsr6CleanEv),
        narrowAccuracy: cwsrNarrowEv.accuracy,
        squashedAccuracy: cwsrSquashedEv.accuracy,
        rot45Accuracy: cwsrRot45Ev.accuracy,
        blindScribbleRejectRate: cwsrScribbleRate,
      },
      a6Proto16: {
        addedHidden: K_ADD,
        addedParameters: K_ADD * POOLED + K_ADD + 11 * K_ADD,
        timeSec: Number(a6TimeSec.toFixed(3)),
        family: stripEval(a6RotEv),
        clean: stripEval(a6CleanEv),
        narrowAccuracy: a6NarrowEv.accuracy,
        squashedAccuracy: a6SquashedEv.accuracy,
        rot45Accuracy: a6Rot45Ev.accuracy,
        blindScribbleRejectRate: a6ScribbleRate,
      },
    },
    a8Ood: {
      calibrationSource: 'val_clean (95% TPR); noise, scribbles, blind spirographs/knots, Fashion-MNIST',
      detectors: oodDetectors,
    },
    checkpointHistory: refCheckpoint.history,
  };

  fs.writeFileSync(path.join(root, 'results_v3.json'), JSON.stringify(resultsOut, null, 2));
  fs.writeFileSync(path.join(root, 'public', 'results.json'), JSON.stringify(resultsOut, null, 2));
  fs.writeFileSync(path.join(root, 'results.json'), JSON.stringify(resultsOut, null, 2));
  console.log(`\nStand 3.1 experiments finished in ${resultsOut.runtime.totalWallTimeSeconds}s.`);
}

main();
