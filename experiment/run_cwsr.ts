import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import zlib from 'node:zlib';
import crypto from 'node:crypto';
import {
  applyDistortion28x28,
  DISTORTION_FAMILIES,
  DistortionFamily,
  mulberry32,
} from './distortions.ts';
import { decodeWeightsPayload, WeightsPayload } from '../src/lib/mlp.ts';

const INPUT_DIM = 784;
const HIDDEN_DIM = 64;
const NUM_CLASSES = 10;
const TRAIN_COUNT = 55000;
const VAL_COUNT = 5000;

function readIdxImages(gzPath: string): { count: number; data: Float32Array } {
  const buf = zlib.gunzipSync(fs.readFileSync(gzPath));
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

function mcnemarExactP(b: number, c: number): number {
  const n = b + c;
  if (n === 0) return 1.0;
  const k = Math.min(b, c);
  const logFact = new Float64Array(n + 1);
  for (let i = 1; i <= n; i++) logFact[i] = logFact[i - 1] + Math.log(i);
  const logHalfN = -n * Math.LN2;
  let pOneSide = 0;
  for (let i = 0; i <= k; i++) {
    pOneSide += Math.exp(logFact[n] - logFact[i] - logFact[n - i] + logHalfN);
  }
  return Math.min(1.0, 2.0 * pOneSide);
}

function computeHiddenActivations(
  w: { W1: Float32Array; b1: Float32Array },
  x: Float32Array,
  n: number
): Float32Array {
  const hAll = new Float32Array(n * HIDDEN_DIM);
  const W1T = new Float32Array(INPUT_DIM * HIDDEN_DIM);
  for (let j = 0; j < HIDDEN_DIM; j++) {
    for (let i = 0; i < INPUT_DIM; i++) {
      W1T[i * HIDDEN_DIM + j] = w.W1[j * INPUT_DIM + i];
    }
  }
  for (let idx = 0; idx < n; idx++) {
    const off = idx * INPUT_DIM;
    const hOff = idx * HIDDEN_DIM;
    for (let j = 0; j < HIDDEN_DIM; j++) hAll[hOff + j] = w.b1[j];
    for (let i = 0; i < INPUT_DIM; i++) {
      const xi = x[off + i];
      if (xi !== 0) {
        const base = i * HIDDEN_DIM;
        for (let j = 0; j < HIDDEN_DIM; j++) hAll[hOff + j] += xi * W1T[base + j];
      }
    }
    for (let j = 0; j < HIDDEN_DIM; j++) {
      if (hAll[hOff + j] < 0) hAll[hOff + j] = 0;
    }
  }
  return hAll;
}

function evaluateFromHidden(
  W2: Float32Array,
  b2: Float32Array,
  hAll: Float32Array,
  y: Uint8Array,
  baselineMask?: Uint8Array,
  keepMask = false
) {
  const n = y.length;
  const logits = new Float64Array(NUM_CLASSES);
  const mask = keepMask || baselineMask ? new Uint8Array(n) : undefined;
  let correct = 0;
  let totalLoss = 0;
  let errConfSum = 0;
  let errCount = 0;
  let fixed = 0;
  let broken = 0;

  for (let idx = 0; idx < n; idx++) {
    const hOff = idx * HIDDEN_DIM;
    const label = y[idx];
    let maxL = -Infinity;
    let pred = 0;
    for (let k = 0; k < NUM_CLASSES; k++) {
      let s = b2[k];
      const row = k * HIDDEN_DIM;
      for (let j = 0; j < HIDDEN_DIM; j++) s += hAll[hOff + j] * W2[row + j];
      logits[k] = s;
      if (s > maxL) {
        maxL = s;
        pred = k;
      }
    }
    let sumExp = 0;
    for (let k = 0; k < NUM_CLASSES; k++) sumExp += Math.exp(logits[k] - maxL);
    const logZ = maxL + Math.log(sumExp);
    totalLoss += logZ - logits[label];
    const conf = Math.exp(logits[pred] - logZ);

    const ok = pred === label ? 1 : 0;
    if (ok) correct++;
    else {
      errConfSum += conf;
      errCount++;
    }
    if (mask) mask[idx] = ok;
    if (baselineMask) {
      if (baselineMask[idx] === 0 && ok === 1) fixed++;
      else if (baselineMask[idx] === 1 && ok === 0) broken++;
    }
  }

  return {
    n,
    correct,
    accuracy: correct / n,
    wilson95: wilsonCI(correct, n),
    loss: totalLoss / n,
    errorMeanConfidence: errCount > 0 ? errConfSum / errCount : 0,
    ...(baselineMask
      ? { flipsFixed: fixed, flipsBroken: broken, mcnemarP: mcnemarExactP(fixed, broken) }
      : {}),
    ...(keepMask && mask ? { correctMask: mask } : {}),
  };
}

/** Symmetric Jacobi Eigendecomposition of D x D covariance matrix (exact, zero-dependency). */
function jacobiEigenSymmetric(A: Float64Array, d: number): { values: Float64Array; vectors: Float64Array } {
  const mat = new Float64Array(A);
  const V = new Float64Array(d * d);
  for (let i = 0; i < d; i++) V[i * d + i] = 1.0;

  const maxSweeps = 40;
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let maxOff = 0;
    for (let p = 0; p < d - 1; p++) {
      for (let q = p + 1; q < d; q++) {
        const v = Math.abs(mat[p * d + q]);
        if (v > maxOff) maxOff = v;
      }
    }
    if (maxOff < 1e-11) break;

    for (let p = 0; p < d - 1; p++) {
      for (let q = p + 1; q < d; q++) {
        const apq = mat[p * d + q];
        if (Math.abs(apq) < 1e-12) continue;
        const app = mat[p * d + p];
        const aqq = mat[q * d + q];
        const tau = (aqq - app) / (2.0 * apq);
        const t =
          tau >= 0
            ? 1.0 / (tau + Math.sqrt(1.0 + tau * tau))
            : -1.0 / (-tau + Math.sqrt(1.0 + tau * tau));
        const c = 1.0 / Math.sqrt(1.0 + t * t);
        const s = t * c;

        mat[p * d + p] = app - t * apq;
        mat[q * d + q] = aqq + t * apq;
        mat[p * d + q] = 0;
        mat[q * d + p] = 0;

        for (let r = 0; r < d; r++) {
          if (r === p || r === q) continue;
          const arp = mat[r * d + p];
          const arq = mat[r * d + q];
          mat[r * d + p] = c * arp - s * arq;
          mat[p * d + r] = mat[r * d + p];
          mat[r * d + q] = s * arp + c * arq;
          mat[q * d + r] = mat[r * d + q];
        }

        for (let r = 0; r < d; r++) {
          const vrp = V[r * d + p];
          const vrq = V[r * d + q];
          V[r * d + p] = c * vrp - s * vrq;
          V[r * d + q] = s * vrp + c * vrq;
        }
      }
    }
  }

  const pairs = Array.from({ length: d }, (_, idx) => ({ idx, val: mat[idx * d + idx] }));
  pairs.sort((a, b) => b.val - a.val);

  const values = new Float64Array(d);
  const vectors = new Float64Array(d * d); // column j is vectors[row * d + j]
  for (let j = 0; j < d; j++) {
    values[j] = Math.max(0, pairs[j].val);
    const srcCol = pairs[j].idx;
    for (let r = 0; r < d; r++) {
      vectors[r * d + j] = V[r * d + srcCol];
    }
  }
  return { values, vectors };
}

/** Solve (A + eps I) X = B via Gauss-Jordan elimination for D x D positive-definite system. */
function solveLinearSystem(A: Float64Array, B: Float64Array, d: number, rhsCols: number): Float64Array {
  const M = new Float64Array(d * d);
  M.set(A);
  const X = new Float64Array(d * rhsCols);
  X.set(B);

  for (let i = 0; i < d; i++) {
    let pivotRow = i;
    let bestVal = Math.abs(M[i * d + i]);
    for (let r = i + 1; r < d; r++) {
      const av = Math.abs(M[r * d + i]);
      if (av > bestVal) {
        bestVal = av;
        pivotRow = r;
      }
    }
    if (pivotRow !== i) {
      for (let c = 0; c < d; c++) {
        const tmp = M[i * d + c];
        M[i * d + c] = M[pivotRow * d + c];
        M[pivotRow * d + c] = tmp;
      }
      for (let c = 0; c < rhsCols; c++) {
        const tmp = X[i * rhsCols + c];
        X[i * rhsCols + c] = X[pivotRow * rhsCols + c];
        X[pivotRow * rhsCols + c] = tmp;
      }
    }
    const diag = M[i * d + i];
    const invDiag = Math.abs(diag) > 1e-12 ? 1.0 / diag : 0;
    for (let c = 0; c < d; c++) M[i * d + c] *= invDiag;
    for (let c = 0; c < rhsCols; c++) X[i * rhsCols + c] *= invDiag;

    for (let r = 0; r < d; r++) {
      if (r === i) continue;
      const factor = M[r * d + i];
      if (factor === 0) continue;
      for (let c = 0; c < d; c++) M[r * d + c] -= factor * M[i * d + c];
      for (let c = 0; c < rhsCols; c++) X[r * rhsCols + c] -= factor * X[i * rhsCols + c];
    }
  }
  return X;
}

/**
 * Counterfactual Weight-Space Repair (CWSR) - Eq. 4 & Eq. 6
 * Adapted directly from Turtsevych (2026) to classification head W2 [10 x 64].
 */
function applyCwsrPatch(params: {
  W2_0: Float32Array;
  b2_0: Float32Array;
  H_nom: Float32Array; // [nNom * 64]
  nNom: number;
  H_rep: Float32Array; // [nRep * 64]
  y_rep: Uint8Array;
  nRep: number;
  nullKeepVarianceRatio: number; // e.g. 0.90 -> project out top 90% nominal energy subspace
  gamma: number; // Tikhonov regularization
  targetBoost: number; // desired logit shift on misclassified classes
  topK: number | null; // null = full 640-weight Eq. 6; number = sparse masked top-k via Eq. 4
}) {
  const { W2_0, b2_0, H_nom, nNom, H_rep, y_rep, nRep, nullKeepVarianceRatio, gamma, targetBoost, topK } = params;
  const tStart = performance.now();

  // 1. Empirical nominal activation covariance Sigma_nom = (1/N) H_nom H_nom^T [64 x 64]
  const Sigma = new Float64Array(HIDDEN_DIM * HIDDEN_DIM);
  for (let n = 0; n < nNom; n++) {
    const off = n * HIDDEN_DIM;
    for (let i = 0; i < HIDDEN_DIM; i++) {
      const hi = H_nom[off + i];
      if (hi === 0) continue;
      const row = i * HIDDEN_DIM;
      for (let j = 0; j < HIDDEN_DIM; j++) {
        Sigma[row + j] += hi * H_nom[off + j];
      }
    }
  }
  for (let i = 0; i < Sigma.length; i++) Sigma[i] /= nNom;

  const hVar = new Float64Array(HIDDEN_DIM);
  for (let j = 0; j < HIDDEN_DIM; j++) hVar[j] = Sigma[j * HIDDEN_DIM + j];

  const { values, vectors } = jacobiEigenSymmetric(Sigma, HIDDEN_DIM);
  let totalEig = 0;
  for (let j = 0; j < HIDDEN_DIM; j++) totalEig += values[j];
  let cumEig = 0;
  let rPrin = 0;
  while (rPrin < HIDDEN_DIM - 4 && cumEig / (totalEig || 1) < nullKeepVarianceRatio) {
    cumEig += values[rPrin];
    rPrin++;
  }

  // Orthogonal null-space projector P_perp = I - U_prin U_prin^T [64 x 64]
  const Pperp = new Float64Array(HIDDEN_DIM * HIDDEN_DIM);
  for (let i = 0; i < HIDDEN_DIM; i++) {
    for (let j = 0; j < HIDDEN_DIM; j++) {
      let dot = 0;
      for (let r = 0; r < rPrin; r++) {
        dot += vectors[i * HIDDEN_DIM + r] * vectors[j * HIDDEN_DIM + r];
      }
      Pperp[i * HIDDEN_DIM + j] = (i === j ? 1.0 : 0.0) - dot;
    }
  }

  // 2. Partition repair set into crashing tail subset T_tail and surviving safe subset T_safe,
  //    computing contrastive attribution A[k, j] (Eq. 4) and target counterfactual logit delta dU_target
  const meanTailGradH = new Float64Array(NUM_CLASSES * HIDDEN_DIM);
  const meanSafeGradH = new Float64Array(NUM_CLASSES * HIDDEN_DIM);
  const tailIndices: number[] = [];
  const dU_list: Float64Array[] = [];
  let safeCount = 0;

  const logits = new Float64Array(NUM_CLASSES);
  const probs = new Float64Array(NUM_CLASSES);

  for (let n = 0; n < nRep; n++) {
    const off = n * HIDDEN_DIM;
    const label = y_rep[n];
    let maxL = -Infinity;
    let pred = 0;
    for (let k = 0; k < NUM_CLASSES; k++) {
      let s = b2_0[k];
      const row = k * HIDDEN_DIM;
      for (let j = 0; j < HIDDEN_DIM; j++) s += W2_0[row + j] * H_rep[off + j];
      logits[k] = s;
      if (s > maxL) {
        maxL = s;
        pred = k;
      }
    }
    let sumExp = 0;
    for (let k = 0; k < NUM_CLASSES; k++) {
      probs[k] = Math.exp(logits[k] - maxL);
      sumExp += probs[k];
    }
    for (let k = 0; k < NUM_CLASSES; k++) probs[k] /= sumExp;

    const isFail = pred !== label;
    if (isFail) {
      tailIndices.push(n);
      const du = new Float64Array(NUM_CLASSES);
      // Desired logit shift: raise true class above wrong pred by targetBoost margin
      const gap = Math.max(0, logits[pred] - logits[label]) + targetBoost;
      du[label] = gap;
      du[pred] = -0.8 * gap;
      dU_list.push(du);
    } else {
      safeCount++;
    }

    const targetAcc = isFail ? meanTailGradH : meanSafeGradH;
    for (let k = 0; k < NUM_CLASSES; k++) {
      const g_k = probs[k] - (k === label ? 1.0 : 0.0);
      const row = k * HIDDEN_DIM;
      for (let j = 0; j < HIDDEN_DIM; j++) {
        targetAcc[row + j] += g_k * H_rep[off + j];
      }
    }
  }

  const tailCount = Math.max(1, tailIndices.length);
  const safeDenom = Math.max(1, safeCount);
  const scores: Array<{ k: number; j: number; score: number }> = [];
  for (let k = 0; k < NUM_CLASSES; k++) {
    for (let j = 0; j < HIDDEN_DIM; j++) {
      const idx = k * HIDDEN_DIM + j;
      const diff = meanTailGradH[idx] / tailCount - meanSafeGradH[idx] / safeDenom;
      const denom = Math.sqrt(hVar[j]) + 1e-4;
      scores.push({ k, j, score: Math.abs(diff) / denom });
    }
  }

  // Active mask M2
  const M2 = new Uint8Array(NUM_CLASSES * HIDDEN_DIM);
  if (topK === null || topK >= NUM_CLASSES * HIDDEN_DIM) {
    M2.fill(1);
  } else {
    scores.sort((a, b) => b.score - a.score);
    for (let s = 0; s < topK; s++) {
      M2[scores[s].k * HIDDEN_DIM + scores[s].j] = 1;
    }
  }

  // 3. Project H_tail through nominal null space: H_proj = P_perp * H_tail [64 x tailCount]
  const nTail = tailIndices.length;
  const H_proj = new Float64Array(HIDDEN_DIM * nTail);
  for (let tIdx = 0; tIdx < nTail; tIdx++) {
    const hOff = tailIndices[tIdx] * HIDDEN_DIM;
    for (let i = 0; i < HIDDEN_DIM; i++) {
      let s = 0;
      const row = i * HIDDEN_DIM;
      for (let j = 0; j < HIDDEN_DIM; j++) {
        s += Pperp[row + j] * H_rep[hOff + j];
      }
      H_proj[i * nTail + tIdx] = s;
    }
  }

  const W2_new = new Float32Array(W2_0);
  let changedWeights = 0;
  let sumSqDelta = 0;

  if (topK === null || topK >= NUM_CLASSES * HIDDEN_DIM) {
    // Full Eq. (6): solve across all 64 hidden dims, right-multiplied by P_perp
    const G = new Float64Array(HIDDEN_DIM * HIDDEN_DIM);
    const rhs = new Float64Array(HIDDEN_DIM * NUM_CLASSES);

    for (let i = 0; i < HIDDEN_DIM; i++) {
      const iOff = i * nTail;
      for (let j = i; j < HIDDEN_DIM; j++) {
        const jOff = j * nTail;
        let dot = 0;
        for (let t = 0; t < nTail; t++) dot += H_proj[iOff + t] * H_proj[jOff + t];
        G[i * HIDDEN_DIM + j] = dot + (i === j ? gamma : 0);
        G[j * HIDDEN_DIM + i] = G[i * HIDDEN_DIM + j];
      }
      for (let k = 0; k < NUM_CLASSES; k++) {
        let dotU = 0;
        for (let t = 0; t < nTail; t++) dotU += H_proj[iOff + t] * dU_list[t][k];
        rhs[i * NUM_CLASSES + k] = dotU;
      }
    }

    const Z = solveLinearSystem(G, rhs, HIDDEN_DIM, NUM_CLASSES);
    for (let k = 0; k < NUM_CLASSES; k++) {
      for (let j = 0; j < HIDDEN_DIM; j++) {
        const idx = k * HIDDEN_DIM + j;
        let pz = 0;
        const rowP = j * HIDDEN_DIM;
        for (let i = 0; i < HIDDEN_DIM; i++) pz += Pperp[rowP + i] * Z[i * NUM_CLASSES + k];
        W2_new[idx] = W2_0[idx] + pz;
        if (Math.abs(pz) > 1e-6) changedWeights++;
        sumSqDelta += pz * pz;
      }
    }
  } else {
    // Sparse Eq. (5) constrained directly to supp(dW2) subseteq Omega_k inside nominal null space:
    // For each class row k, keep active synapses S_k, minimize ||dw_k H_proj[S_k] - dU[k]||^2 + gamma ||dw_k||^2
    // Notice row vector dw_k lies on active coords, so we solve (H_proj[S_k] H_proj[S_k]^T + gamma I) dw_k = H_proj[S_k] dU[k]^T
    for (let k = 0; k < NUM_CLASSES; k++) {
      const activeJ: number[] = [];
      for (let j = 0; j < HIDDEN_DIM; j++) {
        if (M2[k * HIDDEN_DIM + j] === 1) activeJ.push(j);
      }
      const m = activeJ.length;
      if (m === 0) continue;

      const Gk = new Float64Array(m * m);
      const rhsk = new Float64Array(m);
      for (let a = 0; a < m; a++) {
        const jaOff = activeJ[a] * nTail;
        for (let b = a; b < m; b++) {
          const jbOff = activeJ[b] * nTail;
          let dot = 0;
          for (let t = 0; t < nTail; t++) dot += H_proj[jaOff + t] * H_proj[jbOff + t];
          Gk[a * m + b] = dot + (a === b ? gamma : 0);
          Gk[b * m + a] = Gk[a * m + b];
        }
        let dotU = 0;
        for (let t = 0; t < nTail; t++) dotU += H_proj[jaOff + t] * dU_list[t][k];
        rhsk[a] = dotU;
      }
      const dwk = solveLinearSystem(Gk, rhsk, m, 1);
      for (let a = 0; a < m; a++) {
        const idx = k * HIDDEN_DIM + activeJ[a];
        const dw = dwk[a];
        W2_new[idx] = W2_0[idx] + dw;
        if (Math.abs(dw) > 1e-6) changedWeights++;
        sumSqDelta += dw * dw;
      }
    }
  }

  // Also measure exact nominal output drift RMS across H_nom
  let driftSq = 0;
  for (let n = 0; n < nNom; n++) {
    const hOff = n * HIDDEN_DIM;
    for (let k = 0; k < NUM_CLASSES; k++) {
      let du = 0;
      const row = k * HIDDEN_DIM;
      for (let j = 0; j < HIDDEN_DIM; j++) {
        du += (W2_new[row + j] - W2_0[row + j]) * H_nom[hOff + j];
      }
      driftSq += du * du;
    }
  }
  const nominalLogitRmsDrift = Math.sqrt(driftSq / (nNom * NUM_CLASSES));
  const timeMs = performance.now() - tStart;

  return {
    W2_new,
    b2_new: new Float32Array(b2_0),
    rPrin,
    tailCount,
    changedWeights,
    l2Delta: Math.sqrt(sumSqDelta),
    nominalLogitRmsDrift,
    timeMs,
  };
}

function buildDistortedSet(srcX: Float32Array, count: number, family: DistortionFamily): Float32Array {
  const out = new Float32Array(count * INPUT_DIM);
  for (let i = 0; i < count; i++) {
    applyDistortion28x28(srcX, i * INPUT_DIM, family, out, i * INPUT_DIM);
  }
  return out;
}

function main() {
  const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
  const rawDir = path.join(root, 'data', 'raw');
  const trainAllX = readIdxImages(path.join(rawDir, 'train-images-idx3-ubyte.gz')).data;
  const trainAllY = readIdxLabels(path.join(rawDir, 'train-labels-idx1-ubyte.gz'));
  const testCleanX = readIdxImages(path.join(rawDir, 't10k-images-idx3-ubyte.gz')).data;
  const testCleanY = readIdxLabels(path.join(rawDir, 't10k-labels-idx1-ubyte.gz'));

  const baseW = decodeWeightsPayload(
    JSON.parse(fs.readFileSync(path.join(root, 'public', 'weights', 'baseline_mlp.json'), 'utf-8')) as WeightsPayload
  );

  // Reconstruct deterministic 55k / 5k val split + replay_1000 identically to run_all.ts
  const rngSplit = mulberry32(42);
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

  const valCleanX = new Float32Array(VAL_COUNT * INPUT_DIM);
  const valCleanY = new Uint8Array(VAL_COUNT);
  for (let i = 0; i < VAL_COUNT; i++) {
    const src = valIndices[i];
    valCleanX.set(trainAllX.subarray(src * INPUT_DIM, (src + 1) * INPUT_DIM), i * INPUT_DIM);
    valCleanY[i] = trainAllY[src];
  }
  const valCleanH = computeHiddenActivations(baseW, valCleanX, VAL_COUNT);

  // Replay 1000 nominal clean samples
  const rngReplay = mulberry32(0);
  const replayPerm = new Int32Array(TRAIN_COUNT);
  for (let i = 0; i < TRAIN_COUNT; i++) replayPerm[i] = i;
  for (let i = TRAIN_COUNT - 1; i > 0; i--) {
    const j = Math.floor(rngReplay() * (i + 1));
    const tmp = replayPerm[i];
    replayPerm[i] = replayPerm[j];
    replayPerm[j] = tmp;
  }
  const replayUsed = new Set<number>();
  const replayX = new Float32Array(1000 * INPUT_DIM);
  for (let i = 0; i < 1000; i++) {
    const trainIdx = train55kIndices[replayPerm[i]];
    replayUsed.add(trainIdx);
    replayX.set(trainAllX.subarray(trainIdx * INPUT_DIM, (trainIdx + 1) * INPUT_DIM), i * INPUT_DIM);
  }
  const replayH = computeHiddenActivations(baseW, replayX, 1000);
  const nonReplayTrain = Array.from(train55kIndices).filter((idx) => !replayUsed.has(idx));

  const buildRepairSet = (family: DistortionFamily, seed: number) => {
    const rngR = mulberry32(seed * 10007 + family.charCodeAt(0) * 97);
    const pool = new Int32Array(nonReplayTrain);
    for (let i = pool.length - 1; i > 0; i--) {
      const j = Math.floor(rngR() * (i + 1));
      const tmp = pool[i];
      pool[i] = pool[j];
      pool[j] = tmp;
    }
    const rX = new Float32Array(1000 * INPUT_DIM);
    const rY = new Uint8Array(1000);
    for (let i = 0; i < 1000; i++) {
      const idx = pool[i];
      applyDistortion28x28(trainAllX, idx * INPUT_DIM, family, rX, i * INPUT_DIM);
      rY[i] = trainAllY[idx];
    }
    return { rH: computeHiddenActivations(baseW, rX, 1000), rY };
  };

  // Tune hyperparams (nullKeepVarianceRatio, gamma, targetBoost) strictly on VAL (narrow)!
  console.log('Tuning CWSR hyperparameters strictly on val_clean + val_narrow...');
  const valNarrowX = buildDistortedSet(valCleanX, VAL_COUNT, 'narrow');
  const valNarrowH = computeHiddenActivations(baseW, valNarrowX, VAL_COUNT);
  const repairNarrowSeed0 = buildRepairSet('narrow', 0);

  let bestCfg = { ratio: 0.85, gamma: 200.0, boost: 2.0, score: -Infinity };
  for (const ratio of [0.85, 0.90, 0.95]) {
    for (const gamma of [50.0, 150.0, 400.0, 800.0]) {
      for (const boost of [2.0, 4.0]) {
        const res = applyCwsrPatch({
          W2_0: baseW.W2,
          b2_0: baseW.b2,
          H_nom: replayH,
          nNom: 1000,
          H_rep: repairNarrowSeed0.rH,
          y_rep: repairNarrowSeed0.rY,
          nRep: 1000,
          nullKeepVarianceRatio: ratio,
          gamma,
          targetBoost: boost,
          topK: 640,
        });
        const vn = evaluateFromHidden(res.W2_new, res.b2_new, valNarrowH, valCleanY);
        const vc = evaluateFromHidden(res.W2_new, res.b2_new, valCleanH, valCleanY);
        // Require high clean retention (>=96.5%) while maximizing val_narrow accuracy
        const score = vc.accuracy >= 0.965 ? vn.accuracy + 0.5 * vc.accuracy : vn.accuracy - 2.0 * (0.965 - vc.accuracy);
        if (score > bestCfg.score) {
          bestCfg = { ratio, gamma, boost, score };
        }
      }
    }
  }
  console.log('Selected CWSR hyperparams on VAL:', bestCfg);

  // Evaluate CWSR across all 6 families (Full Eq. 6 and Sparse Top-50 Eq. 4+6)
  const testCleanH = computeHiddenActivations(baseW, testCleanX, 10000);
  const baseCleanEval = evaluateFromHidden(baseW.W2, baseW.b2, testCleanH, testCleanY, undefined, true);

  const cwsrResults: Record<string, any> = {};
  let savedNarrowTop50Weights: { W2_new: Float32Array; b2_new: Float32Array; meta: any } | null = null;
  let savedNarrowFullWeights: { W2_new: Float32Array; b2_new: Float32Array; meta: any } | null = null;

  for (const fam of DISTORTION_FAMILIES) {
    const testFamX = buildDistortedSet(testCleanX, 10000, fam);
    const testFamH = computeHiddenActivations(baseW, testFamX, 10000);
    const baseFamEval = evaluateFromHidden(baseW.W2, baseW.b2, testFamH, testCleanY, undefined, true);
    const rep = buildRepairSet(fam, 0);

    const runVariant = (topK: number | null) => {
      const patch = applyCwsrPatch({
        W2_0: baseW.W2,
        b2_0: baseW.b2,
        H_nom: replayH,
        nNom: 1000,
        H_rep: rep.rH,
        y_rep: rep.rY,
        nRep: 1000,
        nullKeepVarianceRatio: bestCfg.ratio,
        gamma: bestCfg.gamma,
        targetBoost: bestCfg.boost,
        topK,
      });
      const famEval = evaluateFromHidden(patch.W2_new, patch.b2_new, testFamH, testCleanY, baseFamEval.correctMask, false);
      const cleanEval = evaluateFromHidden(patch.W2_new, patch.b2_new, testCleanH, testCleanY, baseCleanEval.correctMask, false);
      return {
        topK: topK ?? 640,
        changedWeights: patch.changedWeights,
        rPrin: patch.rPrin,
        tailSamplesInR: patch.tailCount,
        nominalLogitRmsDrift: Number(patch.nominalLogitRmsDrift.toFixed(6)),
        timeMs: Number(patch.timeMs.toFixed(2)),
        family: famEval,
        clean: cleanEval,
        patch,
      };
    };

    const top50 = runVariant(50);
    const fullEq6 = runVariant(null);

    if (fam === 'narrow') {
      savedNarrowTop50Weights = { W2_new: top50.patch.W2_new, b2_new: top50.patch.b2_new, meta: top50 };
      savedNarrowFullWeights = { W2_new: fullEq6.patch.W2_new, b2_new: fullEq6.patch.b2_new, meta: fullEq6 };
    }

    const stripPatch = (v: any) => {
      const { patch, ...rest } = v;
      return rest;
    };

    cwsrResults[fam] = {
      baselineFamilyAcc: baseFamEval.accuracy,
      cwsrTop50: stripPatch(top50),
      cwsrFullEq6: stripPatch(fullEq6),
    };

    console.log(
      `[CWSR ${fam.padEnd(6)}] A0=${(baseFamEval.accuracy * 100).toFixed(2)}% | ` +
        `Top50(${top50.changedWeights}w, ${top50.timeMs.toFixed(1)}ms)=${(top50.family.accuracy * 100).toFixed(2)}% (clean ${(top50.clean.accuracy * 100).toFixed(2)}%, +${top50.family.flipsFixed}/-${top50.clean.flipsBroken}) | ` +
        `Eq6(${fullEq6.changedWeights}w, ${fullEq6.timeMs.toFixed(1)}ms)=${(fullEq6.family.accuracy * 100).toFixed(2)}% (clean ${(fullEq6.clean.accuracy * 100).toFixed(2)}%, +${fullEq6.family.flipsFixed}/-${fullEq6.clean.flipsBroken})`
    );
  }

  // Export BOTH CWSR Top-50 (for sparse 50-synapse parity vs A5b) AND CWSR Eq.6 Full Head
  // Wait: let's export CWSR Eq. 6 as cwsr_narrow_eq6.json so the interactive CWSR Method slot showcases the true closed-form Eq. 6 null-space update (while Top-50 metrics are recorded in results.json)!
  if (savedNarrowFullWeights) {
    const baseRaw = JSON.parse(fs.readFileSync(path.join(root, 'public', 'weights', 'baseline_mlp.json'), 'utf-8'));
    baseRaw.stateId = 'cwsr';
    baseRaw.layers.W2.data_b64 = Buffer.from(savedNarrowFullWeights.W2_new.buffer).toString('base64');
    baseRaw.layers.b2.data_b64 = Buffer.from(savedNarrowFullWeights.b2_new.buffer).toString('base64');
    baseRaw.cwsrMeta = {
      method: 'CWSR (Closed-Form Eq. 6 null-space projection on narrow)',
      nullKeepVarianceRatio: bestCfg.ratio,
      gamma: bestCfg.gamma,
      targetBoost: bestCfg.boost,
      rPrin: savedNarrowFullWeights.meta.rPrin,
      timeMs: savedNarrowFullWeights.meta.timeMs,
    };
    const outPath = path.join(root, 'public', 'weights', 'cwsr_narrow_eq6.json');
    fs.writeFileSync(outPath, JSON.stringify(baseRaw));
    console.log('Saved', outPath);
  }

  // Save full CWSR benchmark inside results.json and public/results.json
  const resultsPath = path.join(root, 'results.json');
  const pubResultsPath = path.join(root, 'public', 'results.json');
  const results = JSON.parse(fs.readFileSync(resultsPath, 'utf-8'));
  results.cwsrBenchmark = {
    description: 'Closed-form Counterfactual Weight-Space Repair (Eq. 4 + Eq. 6, zero gradient steps)',
    hyperparamsValSelected: bestCfg,
    families: cwsrResults,
  };
  fs.writeFileSync(resultsPath, JSON.stringify(results, null, 2), 'utf-8');
  fs.writeFileSync(pubResultsPath, JSON.stringify(results, null, 2), 'utf-8');
  console.log('Updated results.json & public/results.json with cwsrBenchmark.');
}

main();
