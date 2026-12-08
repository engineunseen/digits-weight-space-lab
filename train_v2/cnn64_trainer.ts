import {
  cloneCnnWeights,
  CNN_NUM_CLASSES,
  DecodedCnnWeights,
} from '../src/lib/cnn64.ts';

export interface CnnGradBuffers {
  conv1W: Float32Array;
  conv1b: Float32Array;
  dw2W: Float32Array;
  pw2W: Float32Array;
  b2: Float32Array;
  dw3W: Float32Array;
  pw3W: Float32Array;
  b3: Float32Array;
  fc1W: Float32Array;
  fc1b: Float32Array;
  headW: Float32Array;
  headb: Float32Array;
}

export interface CnnTrainScratch {
  xPad: Float32Array;       // 66*66
  c1: Float32Array;         // C1*32*32
  p1Idx: Int32Array;        // C1*16*16
  p1Pad: Float32Array;      // C1*18*18
  d2: Float32Array;         // C1*16*16
  c2: Float32Array;         // C2*16*16
  p2Idx: Int32Array;        // C2*8*8
  p2Pad: Float32Array;      // C2*10*10
  d3: Float32Array;         // C2*8*8
  c3: Float32Array;         // C3*8*8
  p3Idx: Int32Array;        // C3*4*4
  p3: Float32Array;         // C3*16
  h: Float32Array;          // hiddenDim
  logits: Float64Array;     // numClasses
  probs: Float64Array;      // numClasses
  dh: Float32Array;
  dp3: Float32Array;
  dc3: Float32Array;
  dd3: Float32Array;
  dp2: Float32Array;
  dc2: Float32Array;
  dd2: Float32Array;
  dp1: Float32Array;
  dc1: Float32Array;
}

export function createCnnGradBuffers(
  hiddenDim = 96,
  numClasses = CNN_NUM_CLASSES,
  c1 = 16,
  c2 = 32,
  c3 = 48
): CnnGradBuffers {
  const pooled = c3 * 16;
  return {
    conv1W: new Float32Array(c1 * 9),
    conv1b: new Float32Array(c1),
    dw2W: new Float32Array(c1 * 9),
    pw2W: new Float32Array(c2 * c1),
    b2: new Float32Array(c2),
    dw3W: new Float32Array(c2 * 9),
    pw3W: new Float32Array(c3 * c2),
    b3: new Float32Array(c3),
    fc1W: new Float32Array(hiddenDim * pooled),
    fc1b: new Float32Array(hiddenDim),
    headW: new Float32Array(numClasses * hiddenDim),
    headb: new Float32Array(numClasses),
  };
}

export function zeroGradBuffers(g: CnnGradBuffers): void {
  g.conv1W.fill(0);
  g.conv1b.fill(0);
  g.dw2W.fill(0);
  g.pw2W.fill(0);
  g.b2.fill(0);
  g.dw3W.fill(0);
  g.pw3W.fill(0);
  g.b3.fill(0);
  g.fc1W.fill(0);
  g.fc1b.fill(0);
  g.headW.fill(0);
  g.headb.fill(0);
}

export function createCnnTrainScratch(
  hiddenDim = 96,
  numClasses = CNN_NUM_CLASSES,
  c1 = 16,
  c2 = 32,
  c3 = 48
): CnnTrainScratch {
  const pooled = c3 * 16;
  return {
    xPad: new Float32Array(66 * 66),
    c1: new Float32Array(c1 * 32 * 32),
    p1Idx: new Int32Array(c1 * 16 * 16),
    p1Pad: new Float32Array(c1 * 18 * 18),
    d2: new Float32Array(c1 * 16 * 16),
    c2: new Float32Array(c2 * 16 * 16),
    p2Idx: new Int32Array(c2 * 8 * 8),
    p2Pad: new Float32Array(c2 * 10 * 10),
    d3: new Float32Array(c2 * 8 * 8),
    c3: new Float32Array(c3 * 8 * 8),
    p3Idx: new Int32Array(c3 * 4 * 4),
    p3: new Float32Array(pooled),
    h: new Float32Array(hiddenDim),
    logits: new Float64Array(numClasses),
    probs: new Float64Array(numClasses),
    dh: new Float32Array(hiddenDim),
    dp3: new Float32Array(pooled),
    dc3: new Float32Array(c3 * 8 * 8),
    dd3: new Float32Array(c2 * 8 * 8),
    dp2: new Float32Array(c2 * 8 * 8),
    dc2: new Float32Array(c2 * 16 * 16),
    dd2: new Float32Array(c1 * 16 * 16),
    dp1: new Float32Array(c1 * 16 * 16),
    dc1: new Float32Array(c1 * 32 * 32),
  };
}

export function accumulateBackpropSingle(
  input64: Float32Array,
  inputOffset: number,
  targetLabel: number,
  sampleWeight: number,
  w: DecodedCnnWeights,
  sc: CnnTrainScratch,
  grad: CnnGradBuffers,
  headOnly = false
): { loss: number; correct: boolean } {
  const C1 = w.c1Channels;
  const C2 = w.c2Channels;
  const C3 = w.c3Channels;
  const P = w.pooledDim;
  const H = w.hiddenDim;
  const C = w.numClasses;
  const { conv1W, conv1b, dw2W, pw2W, b2, dw3W, pw3W, b3, fc1W, fc1b, headW, headb } = w;

  // Forward
  const xPad = sc.xPad;
  xPad.fill(0);
  for (let y = 0; y < 64; y++) {
    const sr = inputOffset + y * 64;
    const dr = (y + 1) * 66 + 1;
    for (let x = 0; x < 64; x++) xPad[dr + x] = input64[sr + x];
  }

  const c1Buf = sc.c1;
  for (let oc = 0; oc < C1; oc++) {
    const ko = oc * 9;
    const k0 = conv1W[ko], k1 = conv1W[ko + 1], k2 = conv1W[ko + 2],
          k3 = conv1W[ko + 3], k4 = conv1W[ko + 4], k5 = conv1W[ko + 5],
          k6 = conv1W[ko + 6], k7 = conv1W[ko + 7], k8 = conv1W[ko + 8];
    const bias = conv1b[oc];
    const co = oc * 1024;
    for (let oy = 0; oy < 32; oy++) {
      const r0 = oy * 2 * 66, r1 = r0 + 66, r2 = r1 + 66, outRow = co + oy * 32;
      for (let ox = 0; ox < 32; ox++) {
        const ix = ox * 2;
        const s =
          bias +
          xPad[r0 + ix] * k0 + xPad[r0 + ix + 1] * k1 + xPad[r0 + ix + 2] * k2 +
          xPad[r1 + ix] * k3 + xPad[r1 + ix + 1] * k4 + xPad[r1 + ix + 2] * k5 +
          xPad[r2 + ix] * k6 + xPad[r2 + ix + 1] * k7 + xPad[r2 + ix + 2] * k8;
        c1Buf[outRow + ox] = s > 0 ? s : 0;
      }
    }
  }

  const p1Pad = sc.p1Pad;
  const p1Idx = sc.p1Idx;
  for (let c = 0; c < C1; c++) {
    const ci = c * 1024, poPad = c * 324, poIdx = c * 256;
    for (let y = 0; y < 16; y++) {
      const r0 = ci + y * 2 * 32, r1 = r0 + 32;
      const pr = poPad + (y + 1) * 18 + 1;
      for (let xx = 0; xx < 16; xx++) {
        const x2 = xx * 2;
        const i0 = r0 + x2, i1 = r0 + x2 + 1, i2 = r1 + x2, i3 = r1 + x2 + 1;
        let bestIdx = i0, bestV = c1Buf[i0];
        if (c1Buf[i1] > bestV) { bestV = c1Buf[i1]; bestIdx = i1; }
        if (c1Buf[i2] > bestV) { bestV = c1Buf[i2]; bestIdx = i2; }
        if (c1Buf[i3] > bestV) { bestV = c1Buf[i3]; bestIdx = i3; }
        p1Pad[pr + xx] = bestV;
        p1Idx[poIdx + y * 16 + xx] = bestIdx;
      }
    }
  }

  const d2Buf = sc.d2;
  for (let c = 0; c < C1; c++) {
    const pi = c * 324, co = c * 256, ko = c * 9;
    const k0 = dw2W[ko], k1 = dw2W[ko + 1], k2 = dw2W[ko + 2],
          k3 = dw2W[ko + 3], k4 = dw2W[ko + 4], k5 = dw2W[ko + 5],
          k6 = dw2W[ko + 6], k7 = dw2W[ko + 7], k8 = dw2W[ko + 8];
    for (let y = 0; y < 16; y++) {
      const r0 = pi + y * 18, r1 = r0 + 18, r2 = r1 + 18, outRow = co + y * 16;
      for (let xx = 0; xx < 16; xx++) {
        d2Buf[outRow + xx] =
          p1Pad[r0 + xx] * k0 + p1Pad[r0 + xx + 1] * k1 + p1Pad[r0 + xx + 2] * k2 +
          p1Pad[r1 + xx] * k3 + p1Pad[r1 + xx + 1] * k4 + p1Pad[r1 + xx + 2] * k5 +
          p1Pad[r2 + xx] * k6 + p1Pad[r2 + xx + 1] * k7 + p1Pad[r2 + xx + 2] * k8;
      }
    }
  }

  const c2Buf = sc.c2;
  for (let oc = 0; oc < C2; oc++) {
    const co = oc * 256, wo = oc * C1, bias = b2[oc];
    for (let i = 0; i < 256; i++) {
      let s = bias;
      for (let ic = 0; ic < C1; ic++) s += d2Buf[ic * 256 + i] * pw2W[wo + ic];
      c2Buf[co + i] = s > 0 ? s : 0;
    }
  }

  const p2Pad = sc.p2Pad;
  const p2Idx = sc.p2Idx;
  for (let c = 0; c < C2; c++) {
    const ci = c * 256, poPad = c * 100, poIdx = c * 64;
    for (let y = 0; y < 8; y++) {
      const r0 = ci + y * 2 * 16, r1 = r0 + 16;
      const pr = poPad + (y + 1) * 10 + 1;
      for (let xx = 0; xx < 8; xx++) {
        const x2 = xx * 2;
        const i0 = r0 + x2, i1 = r0 + x2 + 1, i2 = r1 + x2, i3 = r1 + x2 + 1;
        let bestIdx = i0, bestV = c2Buf[i0];
        if (c2Buf[i1] > bestV) { bestV = c2Buf[i1]; bestIdx = i1; }
        if (c2Buf[i2] > bestV) { bestV = c2Buf[i2]; bestIdx = i2; }
        if (c2Buf[i3] > bestV) { bestV = c2Buf[i3]; bestIdx = i3; }
        p2Pad[pr + xx] = bestV;
        p2Idx[poIdx + y * 8 + xx] = bestIdx;
      }
    }
  }

  const d3Buf = sc.d3;
  for (let c = 0; c < C2; c++) {
    const pi = c * 100, co = c * 64, ko = c * 9;
    const k0 = dw3W[ko], k1 = dw3W[ko + 1], k2 = dw3W[ko + 2],
          k3 = dw3W[ko + 3], k4 = dw3W[ko + 4], k5 = dw3W[ko + 5],
          k6 = dw3W[ko + 6], k7 = dw3W[ko + 7], k8 = dw3W[ko + 8];
    for (let y = 0; y < 8; y++) {
      const r0 = pi + y * 10, r1 = r0 + 10, r2 = r1 + 10, outRow = co + y * 8;
      for (let xx = 0; xx < 8; xx++) {
        d3Buf[outRow + xx] =
          p2Pad[r0 + xx] * k0 + p2Pad[r0 + xx + 1] * k1 + p2Pad[r0 + xx + 2] * k2 +
          p2Pad[r1 + xx] * k3 + p2Pad[r1 + xx + 1] * k4 + p2Pad[r1 + xx + 2] * k5 +
          p2Pad[r2 + xx] * k6 + p2Pad[r2 + xx + 1] * k7 + p2Pad[r2 + xx + 2] * k8;
      }
    }
  }

  const c3Buf = sc.c3;
  for (let oc = 0; oc < C3; oc++) {
    const co = oc * 64, wo = oc * C2, bias = b3[oc];
    for (let i = 0; i < 64; i++) {
      let s = bias;
      for (let ic = 0; ic < C2; ic++) s += d3Buf[ic * 64 + i] * pw3W[wo + ic];
      c3Buf[co + i] = s > 0 ? s : 0;
    }
  }

  const p3Buf = sc.p3;
  const p3Idx = sc.p3Idx;
  for (let c = 0; c < C3; c++) {
    const ci = c * 64, po = c * 16;
    for (let y = 0; y < 4; y++) {
      const r0 = ci + y * 2 * 8, r1 = r0 + 8, pr = po + y * 4;
      for (let xx = 0; xx < 4; xx++) {
        const x2 = xx * 2;
        const i0 = r0 + x2, i1 = r0 + x2 + 1, i2 = r1 + x2, i3 = r1 + x2 + 1;
        let bestIdx = i0, bestV = c3Buf[i0];
        if (c3Buf[i1] > bestV) { bestV = c3Buf[i1]; bestIdx = i1; }
        if (c3Buf[i2] > bestV) { bestV = c3Buf[i2]; bestIdx = i2; }
        if (c3Buf[i3] > bestV) { bestV = c3Buf[i3]; bestIdx = i3; }
        p3Buf[pr + xx] = bestV;
        p3Idx[pr + xx] = bestIdx;
      }
    }
  }

  for (let j = 0; j < H; j++) {
    let s = fc1b[j];
    const row = j * P;
    for (let i = 0; i < P; i++) {
      const v = p3Buf[i];
      if (v !== 0) s += v * fc1W[row + i];
    }
    sc.h[j] = s > 0 ? s : 0;
  }

  let maxL = -Infinity;
  let pred = 0;
  for (let k = 0; k < C; k++) {
    let s = headb[k];
    const row = k * H;
    for (let j = 0; j < H; j++) {
      const hj = sc.h[j];
      if (hj !== 0) s += hj * headW[row + j];
    }
    sc.logits[k] = s;
    if (s > maxL) {
      maxL = s;
      pred = k;
    }
  }

  let sumExp = 0;
  for (let k = 0; k < C; k++) {
    const e = Math.exp(sc.logits[k] - maxL);
    sc.probs[k] = e;
    sumExp += e;
  }
  for (let k = 0; k < C; k++) sc.probs[k] /= sumExp;

  const loss = (maxL + Math.log(sumExp) - sc.logits[targetLabel]) * sampleWeight;
  const correct = pred === targetLabel;

  // Backward Head
  sc.dh.fill(0);
  for (let k = 0; k < C; k++) {
    const dl = (sc.probs[k] - (k === targetLabel ? 1 : 0)) * sampleWeight;
    grad.headb[k] += dl;
    const row = k * H;
    for (let j = 0; j < H; j++) {
      const hj = sc.h[j];
      if (hj !== 0) {
        grad.headW[row + j] += dl * hj;
        sc.dh[j] += dl * headW[row + j];
      }
    }
  }

  if (headOnly) return { loss, correct };

  // Backward FC1
  sc.dp3.fill(0);
  for (let j = 0; j < H; j++) {
    if (sc.h[j] <= 0) continue;
    const dj = sc.dh[j];
    grad.fc1b[j] += dj;
    const row = j * P;
    for (let i = 0; i < P; i++) {
      const pi = p3Buf[i];
      if (pi !== 0) {
        grad.fc1W[row + i] += dj * pi;
        sc.dp3[i] += dj * fc1W[row + i];
      }
    }
  }

  // Backward MaxPool3 -> dc3
  sc.dc3.fill(0);
  for (let i = 0; i < P; i++) {
    const idx = p3Idx[i];
    if (c3Buf[idx] > 0) sc.dc3[idx] += sc.dp3[i];
  }

  // Backward PWConv3 (C2 -> C3)
  sc.dd3.fill(0);
  for (let oc = 0; oc < C3; oc++) {
    const co = oc * 64, wo = oc * C2;
    let db = 0;
    for (let i = 0; i < 64; i++) {
      const dc = c3Buf[co + i] > 0 ? sc.dc3[co + i] : 0;
      if (dc === 0) continue;
      db += dc;
      for (let ic = 0; ic < C2; ic++) {
        grad.pw3W[wo + ic] += dc * d3Buf[ic * 64 + i];
        sc.dd3[ic * 64 + i] += dc * pw3W[wo + ic];
      }
    }
    grad.b3[oc] += db;
  }

  // Backward DWConv3 (C2 ch, 8x8 on p2Pad 10x10)
  sc.dp2.fill(0);
  for (let c = 0; c < C2; c++) {
    const pi = c * 100, co = c * 64, po = c * 64, ko = c * 9;
    const k0 = dw3W[ko], k1 = dw3W[ko + 1], k2 = dw3W[ko + 2],
          k3 = dw3W[ko + 3], k4 = dw3W[ko + 4], k5 = dw3W[ko + 5],
          k6 = dw3W[ko + 6], k7 = dw3W[ko + 7], k8 = dw3W[ko + 8];
    let g0 = 0, g1 = 0, g2 = 0, g3 = 0, g4 = 0, g5 = 0, g6 = 0, g7 = 0, g8 = 0;
    for (let y = 0; y < 8; y++) {
      const r0 = pi + y * 10, r1 = r0 + 10, r2 = r1 + 10;
      const outRow = co + y * 8;
      for (let xx = 0; xx < 8; xx++) {
        const d = sc.dd3[outRow + xx];
        if (d === 0) continue;
        g0 += d * p2Pad[r0 + xx];     g1 += d * p2Pad[r0 + xx + 1]; g2 += d * p2Pad[r0 + xx + 2];
        g3 += d * p2Pad[r1 + xx];     g4 += d * p2Pad[r1 + xx + 1]; g5 += d * p2Pad[r1 + xx + 2];
        g6 += d * p2Pad[r2 + xx];     g7 += d * p2Pad[r2 + xx + 1]; g8 += d * p2Pad[r2 + xx + 2];

        for (let ky = -1; ky <= 1; ky++) {
          const yy = y + ky;
          if (yy < 0 || yy >= 8) continue;
          const kVal = ky === -1 ? k0 : ky === 0 ? k3 : k6;
          const kVal1 = ky === -1 ? k1 : ky === 0 ? k4 : k7;
          const kVal2 = ky === -1 ? k2 : ky === 0 ? k5 : k8;
          const dstRow = po + yy * 8;
          if (xx - 1 >= 0) sc.dp2[dstRow + xx - 1] += d * kVal;
          sc.dp2[dstRow + xx] += d * kVal1;
          if (xx + 1 < 8) sc.dp2[dstRow + xx + 1] += d * kVal2;
        }
      }
    }
    grad.dw3W[ko] += g0; grad.dw3W[ko + 1] += g1; grad.dw3W[ko + 2] += g2;
    grad.dw3W[ko + 3] += g3; grad.dw3W[ko + 4] += g4; grad.dw3W[ko + 5] += g5;
    grad.dw3W[ko + 6] += g6; grad.dw3W[ko + 7] += g7; grad.dw3W[ko + 8] += g8;
  }

  // Backward MaxPool2 -> dc2
  sc.dc2.fill(0);
  for (let i = 0; i < C2 * 64; i++) {
    const idx = p2Idx[i];
    if (c2Buf[idx] > 0) sc.dc2[idx] += sc.dp2[i];
  }

  // Backward PWConv2 (C1 -> C2)
  sc.dd2.fill(0);
  for (let oc = 0; oc < C2; oc++) {
    const co = oc * 256, wo = oc * C1;
    let db = 0;
    for (let i = 0; i < 256; i++) {
      const dc = c2Buf[co + i] > 0 ? sc.dc2[co + i] : 0;
      if (dc === 0) continue;
      db += dc;
      for (let ic = 0; ic < C1; ic++) {
        grad.pw2W[wo + ic] += dc * d2Buf[ic * 256 + i];
        sc.dd2[ic * 256 + i] += dc * pw2W[wo + ic];
      }
    }
    grad.b2[oc] += db;
  }

  // Backward DWConv2 (C1 ch, 16x16 on p1Pad 18x18)
  sc.dp1.fill(0);
  for (let c = 0; c < C1; c++) {
    const pi = c * 324, co = c * 256, po = c * 256, ko = c * 9;
    const k0 = dw2W[ko], k1 = dw2W[ko + 1], k2 = dw2W[ko + 2],
          k3 = dw2W[ko + 3], k4 = dw2W[ko + 4], k5 = dw2W[ko + 5],
          k6 = dw2W[ko + 6], k7 = dw2W[ko + 7], k8 = dw2W[ko + 8];
    let g0 = 0, g1 = 0, g2 = 0, g3 = 0, g4 = 0, g5 = 0, g6 = 0, g7 = 0, g8 = 0;
    for (let y = 0; y < 16; y++) {
      const r0 = pi + y * 18, r1 = r0 + 18, r2 = r1 + 18;
      const outRow = co + y * 16;
      for (let xx = 0; xx < 16; xx++) {
        const d = sc.dd2[outRow + xx];
        if (d === 0) continue;
        g0 += d * p1Pad[r0 + xx];     g1 += d * p1Pad[r0 + xx + 1]; g2 += d * p1Pad[r0 + xx + 2];
        g3 += d * p1Pad[r1 + xx];     g4 += d * p1Pad[r1 + xx + 1]; g5 += d * p1Pad[r1 + xx + 2];
        g6 += d * p1Pad[r2 + xx];     g7 += d * p1Pad[r2 + xx + 1]; g8 += d * p1Pad[r2 + xx + 2];

        for (let ky = -1; ky <= 1; ky++) {
          const yy = y + ky;
          if (yy < 0 || yy >= 16) continue;
          const kv0 = ky === -1 ? k0 : ky === 0 ? k3 : k6;
          const kv1 = ky === -1 ? k1 : ky === 0 ? k4 : k7;
          const kv2 = ky === -1 ? k2 : ky === 0 ? k5 : k8;
          const dstRow = po + yy * 16;
          if (xx - 1 >= 0) sc.dp1[dstRow + xx - 1] += d * kv0;
          sc.dp1[dstRow + xx] += d * kv1;
          if (xx + 1 < 16) sc.dp1[dstRow + xx + 1] += d * kv2;
        }
      }
    }
    grad.dw2W[ko] += g0; grad.dw2W[ko + 1] += g1; grad.dw2W[ko + 2] += g2;
    grad.dw2W[ko + 3] += g3; grad.dw2W[ko + 4] += g4; grad.dw2W[ko + 5] += g5;
    grad.dw2W[ko + 6] += g6; grad.dw2W[ko + 7] += g7; grad.dw2W[ko + 8] += g8;
  }

  // Backward MaxPool1 -> dc1
  sc.dc1.fill(0);
  for (let i = 0; i < C1 * 256; i++) {
    const idx = p1Idx[i];
    if (c1Buf[idx] > 0) sc.dc1[idx] += sc.dp1[i];
  }

  // Backward Conv1 (1 -> C1, 3x3 stride 2 on xPad 66x66)
  for (let oc = 0; oc < C1; oc++) {
    const co = oc * 1024, ko = oc * 9;
    let db = 0;
    let g0 = 0, g1 = 0, g2 = 0, g3 = 0, g4 = 0, g5 = 0, g6 = 0, g7 = 0, g8 = 0;
    for (let oy = 0; oy < 32; oy++) {
      const r0 = oy * 2 * 66, r1 = r0 + 66, r2 = r1 + 66, outRow = co + oy * 32;
      for (let ox = 0; ox < 32; ox++) {
        if (c1Buf[outRow + ox] <= 0) continue;
        const d = sc.dc1[outRow + ox];
        if (d === 0) continue;
        db += d;
        const ix = ox * 2;
        g0 += d * xPad[r0 + ix];     g1 += d * xPad[r0 + ix + 1]; g2 += d * xPad[r0 + ix + 2];
        g3 += d * xPad[r1 + ix];     g4 += d * xPad[r1 + ix + 1]; g5 += d * xPad[r1 + ix + 2];
        g6 += d * xPad[r2 + ix];     g7 += d * xPad[r2 + ix + 1]; g8 += d * xPad[r2 + ix + 2];
      }
    }
    grad.conv1b[oc] += db;
    grad.conv1W[ko] += g0; grad.conv1W[ko + 1] += g1; grad.conv1W[ko + 2] += g2;
    grad.conv1W[ko + 3] += g3; grad.conv1W[ko + 4] += g4; grad.conv1W[ko + 5] += g5;
    grad.conv1W[ko + 6] += g6; grad.conv1W[ko + 7] += g7; grad.conv1W[ko + 8] += g8;
  }

  return { loss, correct };
}

export class CnnAdamOptimizer {
  step = 0;
  m: CnnGradBuffers;
  v: CnnGradBuffers;

  constructor(
    hiddenDim = 96,
    numClasses = CNN_NUM_CLASSES,
    c1 = 16,
    c2 = 32,
    c3 = 48
  ) {
    this.m = createCnnGradBuffers(hiddenDim, numClasses, c1, c2, c3);
    this.v = createCnnGradBuffers(hiddenDim, numClasses, c1, c2, c3);
  }

  private updateArray(
    w: Float32Array,
    g: Float32Array,
    m: Float32Array,
    v: Float32Array,
    lr: number,
    wd: number,
    invScale: number,
    bc1: number,
    bc2: number
  ) {
    const b1 = 0.9;
    const b2 = 0.999;
    const eps = 1e-8;
    for (let i = 0; i < w.length; i++) {
      const gi = g[i] * invScale + wd * w[i];
      const mi = (m[i] = b1 * m[i] + (1 - b1) * gi);
      const vi = (v[i] = b2 * v[i] + (1 - b2) * gi * gi);
      w[i] -= lr * ((mi / bc1) / (Math.sqrt(vi / bc2) + eps));
    }
  }

  apply(
    w: DecodedCnnWeights,
    grad: CnnGradBuffers,
    batchSize: number,
    lr: number,
    weightDecay = 1e-4,
    headOnly = false
  ): void {
    this.step++;
    const bc1 = 1 - Math.pow(0.9, this.step);
    const bc2 = 1 - Math.pow(0.999, this.step);
    const invScale = 1 / batchSize;

    this.updateArray(w.headW, grad.headW, this.m.headW, this.v.headW, lr, weightDecay, invScale, bc1, bc2);
    this.updateArray(w.headb, grad.headb, this.m.headb, this.v.headb, lr, 0, invScale, bc1, bc2);
    if (headOnly) return;

    this.updateArray(w.fc1W, grad.fc1W, this.m.fc1W, this.v.fc1W, lr, weightDecay, invScale, bc1, bc2);
    this.updateArray(w.fc1b, grad.fc1b, this.m.fc1b, this.v.fc1b, lr, 0, invScale, bc1, bc2);
    this.updateArray(w.pw3W, grad.pw3W, this.m.pw3W, this.v.pw3W, lr, weightDecay, invScale, bc1, bc2);
    this.updateArray(w.dw3W, grad.dw3W, this.m.dw3W, this.v.dw3W, lr, weightDecay, invScale, bc1, bc2);
    this.updateArray(w.b3, grad.b3, this.m.b3, this.v.b3, lr, 0, invScale, bc1, bc2);
    this.updateArray(w.pw2W, grad.pw2W, this.m.pw2W, this.v.pw2W, lr, weightDecay, invScale, bc1, bc2);
    this.updateArray(w.dw2W, grad.dw2W, this.m.dw2W, this.v.dw2W, lr, weightDecay, invScale, bc1, bc2);
    this.updateArray(w.b2, grad.b2, this.m.b2, this.v.b2, lr, 0, invScale, bc1, bc2);
    this.updateArray(w.conv1W, grad.conv1W, this.m.conv1W, this.v.conv1W, lr, weightDecay, invScale, bc1, bc2);
    this.updateArray(w.conv1b, grad.conv1b, this.m.conv1b, this.v.conv1b, lr, 0, invScale, bc1, bc2);
  }
}

export function initCnnWeights(
  seed = 42,
  hiddenDim = 96,
  numClasses = CNN_NUM_CLASSES,
  c1 = 16,
  c2 = 32,
  c3 = 48
): DecodedCnnWeights {
  let a = seed >>> 0;
  const rand = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const randn = (std: number) => {
    const u1 = Math.max(1e-7, rand());
    const u2 = rand();
    return std * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };
  const fill = (len: number, fanIn: number) => {
    const arr = new Float32Array(len);
    const std = Math.sqrt(2.0 / fanIn);
    for (let i = 0; i < len; i++) arr[i] = randn(std);
    return arr;
  };

  return cloneCnnWeights({
    stateId: 'baseline_cnn',
    c1Channels: c1,
    c2Channels: c2,
    c3Channels: c3,
    pooledDim: c3 * 16,
    hiddenDim,
    numClasses,
    conv1W: fill(c1 * 9, 9),
    conv1b: new Float32Array(c1),
    dw2W: fill(c1 * 9, 9),
    pw2W: fill(c2 * c1, c1),
    b2: new Float32Array(c2),
    dw3W: fill(c2 * 9, 9),
    pw3W: fill(c3 * c2, c2),
    b3: new Float32Array(c3),
    fc1W: fill(hiddenDim * (c3 * 16), c3 * 16),
    fc1b: new Float32Array(hiddenDim),
    headW: fill(numClasses * hiddenDim, hiddenDim),
    headb: new Float32Array(numClasses),
  });
}
