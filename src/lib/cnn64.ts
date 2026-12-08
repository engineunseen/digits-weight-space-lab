/**
 * Stand 3.0 Reference Architecture: Shape-flexible Depthwise-Separable CNN on 64x64 input
 * (11 classes: 0..9 + Class 10 "Not a digit" OOD).
 *
 * Default v3.0 Reference topology (77,611 params):
 * - Conv1: 1 -> 16 (c1Channels), 3x3 stride 2, pad 1 + ReLU -> c1*32*32, MaxPool2 -> c1*16*16
 * - DWConv2 (c1 ch, 3x3, pad 1) + PWConv2 (c1 -> c2Channels, 1x1) + ReLU -> c2*16*16, MaxPool2 -> c2*8*8
 * - DWConv3 (c2 ch, 3x3, pad 1) + PWConv3 (c2 -> c3Channels, 1x1) + ReLU -> c3*8*8, MaxPool2 -> c3*4*4 (c3*16)
 * - FC1: (c3*16) -> hiddenDim (96 standard, 112 for A6 expansion) + ReLU -> h
 * - Head: hiddenDim -> 11 logits -> Softmax (classes 0..9 + class 10 "Not a digit")
 */

export const CNN_INPUT_SIZE = 64;
export const CNN_NUM_CLASSES = 11;
export const CNN_OOD_CLASS = 10;

export interface EncodedLayer {
  name: string;
  shape: number[];
  dtype: 'float32';
  data_b64: string;
}

export interface CnnWeightsPayload {
  format: 'cnn-64-11-f32-v2' | 'cnn-64-11-f32-v3';
  stateId: string;
  architecture: {
    type: 'CNN-DS';
    inputShape: [1, 64, 64];
    c1Channels?: number;
    c2Channels?: number;
    c3Channels?: number;
    hiddenDim: number;
    numClasses: number;
    parameterCount: number;
    headSynapses: number;
  };
  layers: {
    conv1W: EncodedLayer;
    conv1b: EncodedLayer;
    dw2W: EncodedLayer;
    pw2W: EncodedLayer;
    b2: EncodedLayer;
    dw3W: EncodedLayer;
    pw3W: EncodedLayer;
    b3: EncodedLayer;
    fc1W: EncodedLayer;
    fc1b: EncodedLayer;
    headW: EncodedLayer;
    headb: EncodedLayer;
  };
}

export interface DecodedCnnWeights {
  stateId: string;
  c1Channels: number;
  c2Channels: number;
  c3Channels: number;
  pooledDim: number;
  hiddenDim: number;
  numClasses: number;
  conv1W: Float32Array; // [c1, 9]
  conv1b: Float32Array; // [c1]
  dw2W: Float32Array;   // [c1, 9]
  pw2W: Float32Array;   // [c2, c1]
  b2: Float32Array;     // [c2]
  dw3W: Float32Array;   // [c2, 9]
  pw3W: Float32Array;   // [c3, c2]
  b3: Float32Array;     // [c3]
  fc1W: Float32Array;   // [hiddenDim, c3 * 16]
  fc1b: Float32Array;   // [hiddenDim]
  headW: Float32Array;  // [numClasses, hiddenDim]
  headb: Float32Array;  // [numClasses]
}

export interface CnnSynapseContribution {
  neuronIdx: number;
  activation: number;
  weight: number;
  contribution: number;
}

export interface CnnInferenceResult {
  top1: number;
  confidence: number;
  isOod: boolean;
  oodProbability: number;
  logits: Float64Array;
  probabilities: Float64Array;
  hiddenActivations: Float32Array; // [hiddenDim]
  conv1Maps: Float32Array;         // [c1 * 32 * 32]
  conv3Maps: Float32Array;         // [c3 * 8 * 8]
  pooledFeatures: Float32Array;    // [c3 * 16]
  getClassContributions: (targetClass: number) => CnnSynapseContribution[];
}

export function decodeFloat32Base64(b64: string): Float32Array {
  let bytes: Uint8Array;
  if (typeof Buffer !== 'undefined' && typeof Buffer.from === 'function') {
    const buf = Buffer.from(b64, 'base64');
    bytes = new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  } else {
    const binary = atob(b64);
    bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) {
      bytes[i] = binary.charCodeAt(i);
    }
  }
  const aligned = new Uint8Array(bytes.byteLength);
  aligned.set(bytes);
  return new Float32Array(aligned.buffer);
}

export function encodeFloat32Base64(arr: Float32Array): string {
  const bytes = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
  if (typeof Buffer !== 'undefined' && typeof Buffer.from === 'function') {
    return Buffer.from(bytes).toString('base64');
  }
  let binary = '';
  for (let i = 0; i < bytes.length; i++) binary += String.fromCharCode(bytes[i]);
  return btoa(binary);
}

export function decodeCnnWeightsPayload(payload: CnnWeightsPayload): DecodedCnnWeights {
  const conv1b = decodeFloat32Base64(payload.layers.conv1b.data_b64);
  const b2 = decodeFloat32Base64(payload.layers.b2.data_b64);
  const b3 = decodeFloat32Base64(payload.layers.b3.data_b64);
  const c1Channels = payload.architecture.c1Channels ?? conv1b.length;
  const c2Channels = payload.architecture.c2Channels ?? b2.length;
  const c3Channels = payload.architecture.c3Channels ?? b3.length;

  return {
    stateId: payload.stateId,
    c1Channels,
    c2Channels,
    c3Channels,
    pooledDim: c3Channels * 16,
    hiddenDim: payload.architecture.hiddenDim,
    numClasses: payload.architecture.numClasses,
    conv1W: decodeFloat32Base64(payload.layers.conv1W.data_b64),
    conv1b,
    dw2W: decodeFloat32Base64(payload.layers.dw2W.data_b64),
    pw2W: decodeFloat32Base64(payload.layers.pw2W.data_b64),
    b2,
    dw3W: decodeFloat32Base64(payload.layers.dw3W.data_b64),
    pw3W: decodeFloat32Base64(payload.layers.pw3W.data_b64),
    b3,
    fc1W: decodeFloat32Base64(payload.layers.fc1W.data_b64),
    fc1b: decodeFloat32Base64(payload.layers.fc1b.data_b64),
    headW: decodeFloat32Base64(payload.layers.headW.data_b64),
    headb: decodeFloat32Base64(payload.layers.headb.data_b64),
  };
}

export function countCnnParameters(w: DecodedCnnWeights): number {
  return (
    w.conv1W.length +
    w.conv1b.length +
    w.dw2W.length +
    w.pw2W.length +
    w.b2.length +
    w.dw3W.length +
    w.pw3W.length +
    w.b3.length +
    w.fc1W.length +
    w.fc1b.length +
    w.headW.length +
    w.headb.length
  );
}

export function encodeCnnWeightsPayload(w: DecodedCnnWeights): CnnWeightsPayload {
  const mk = (name: string, shape: number[], arr: Float32Array): EncodedLayer => ({
    name,
    shape,
    dtype: 'float32',
    data_b64: encodeFloat32Base64(arr),
  });
  const c1 = w.c1Channels;
  const c2 = w.c2Channels;
  const c3 = w.c3Channels;

  return {
    format: 'cnn-64-11-f32-v3',
    stateId: w.stateId,
    architecture: {
      type: 'CNN-DS',
      inputShape: [1, 64, 64],
      c1Channels: c1,
      c2Channels: c2,
      c3Channels: c3,
      hiddenDim: w.hiddenDim,
      numClasses: w.numClasses,
      parameterCount: countCnnParameters(w),
      headSynapses: w.headW.length,
    },
    layers: {
      conv1W: mk('conv1W', [c1, 1, 3, 3], w.conv1W),
      conv1b: mk('conv1b', [c1], w.conv1b),
      dw2W: mk('dw2W', [c1, 1, 3, 3], w.dw2W),
      pw2W: mk('pw2W', [c2, c1], w.pw2W),
      b2: mk('b2', [c2], w.b2),
      dw3W: mk('dw3W', [c2, 1, 3, 3], w.dw3W),
      pw3W: mk('pw3W', [c3, c2], w.pw3W),
      b3: mk('b3', [c3], w.b3),
      fc1W: mk('fc1W', [w.hiddenDim, w.pooledDim], w.fc1W),
      fc1b: mk('fc1b', [w.hiddenDim], w.fc1b),
      headW: mk('headW', [w.numClasses, w.hiddenDim], w.headW),
      headb: mk('headb', [w.numClasses], w.headb),
    },
  };
}

export function cloneCnnWeights(w: DecodedCnnWeights, newStateId?: string): DecodedCnnWeights {
  return {
    stateId: newStateId ?? w.stateId,
    c1Channels: w.c1Channels,
    c2Channels: w.c2Channels,
    c3Channels: w.c3Channels,
    pooledDim: w.pooledDim,
    hiddenDim: w.hiddenDim,
    numClasses: w.numClasses,
    conv1W: new Float32Array(w.conv1W),
    conv1b: new Float32Array(w.conv1b),
    dw2W: new Float32Array(w.dw2W),
    pw2W: new Float32Array(w.pw2W),
    b2: new Float32Array(w.b2),
    dw3W: new Float32Array(w.dw3W),
    pw3W: new Float32Array(w.pw3W),
    b3: new Float32Array(w.b3),
    fc1W: new Float32Array(w.fc1W),
    fc1b: new Float32Array(w.fc1b),
    headW: new Float32Array(w.headW),
    headb: new Float32Array(w.headb),
  };
}

export interface CnnForwardScratch {
  xPad: Float32Array;     // 66*66
  c1: Float32Array;       // c1*32*32
  p1Pad: Float32Array;    // c1*18*18
  d2: Float32Array;       // c1*16*16
  c2: Float32Array;       // c2*16*16
  p2Pad: Float32Array;    // c2*10*10
  d3: Float32Array;       // c2*8*8
  c3: Float32Array;       // c3*8*8
  p3: Float32Array;       // c3*4*4
}

export function createForwardScratch(
  c1Channels = 16,
  c2Channels = 32,
  c3Channels = 48
): CnnForwardScratch {
  return {
    xPad: new Float32Array(66 * 66),
    c1: new Float32Array(c1Channels * 32 * 32),
    p1Pad: new Float32Array(c1Channels * 18 * 18),
    d2: new Float32Array(c1Channels * 16 * 16),
    c2: new Float32Array(c2Channels * 16 * 16),
    p2Pad: new Float32Array(c2Channels * 10 * 10),
    d3: new Float32Array(c2Channels * 8 * 8),
    c3: new Float32Array(c3Channels * 8 * 8),
    p3: new Float32Array(c3Channels * 4 * 4),
  };
}

export function forwardCnnBackbone(
  input64: Float32Array,
  inputOffset: number,
  w: DecodedCnnWeights,
  sc: CnnForwardScratch,
  outHidden: Float32Array
): void {
  const {
    conv1W,
    conv1b,
    dw2W,
    pw2W,
    b2,
    dw3W,
    pw3W,
    b3,
    fc1W,
    fc1b,
    c1Channels: C1,
    c2Channels: C2,
    c3Channels: C3,
    pooledDim,
    hiddenDim,
  } = w;

  // Copy 64x64 into padded 66x66
  const xPad = sc.xPad;
  xPad.fill(0);
  for (let y = 0; y < 64; y++) {
    const srcRow = inputOffset + y * 64;
    const dstRow = (y + 1) * 66 + 1;
    for (let x = 0; x < 64; x++) xPad[dstRow + x] = input64[srcRow + x];
  }

  // Conv1: 1 -> C1, 3x3 stride 2 + bias + ReLU
  const c1Buf = sc.c1;
  for (let oc = 0; oc < C1; oc++) {
    const ko = oc * 9;
    const k0 = conv1W[ko], k1 = conv1W[ko + 1], k2 = conv1W[ko + 2],
          k3 = conv1W[ko + 3], k4 = conv1W[ko + 4], k5 = conv1W[ko + 5],
          k6 = conv1W[ko + 6], k7 = conv1W[ko + 7], k8 = conv1W[ko + 8];
    const bias = conv1b[oc];
    const co = oc * 1024;
    for (let oy = 0; oy < 32; oy++) {
      const r0 = oy * 2 * 66, r1 = r0 + 66, r2 = r1 + 66;
      const outRow = co + oy * 32;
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

  // MaxPool1 (32x32 -> 16x16 into padded 18x18)
  const p1Pad = sc.p1Pad;
  for (let c = 0; c < C1; c++) {
    const ci = c * 1024, po = c * 324;
    for (let y = 0; y < 16; y++) {
      const r0 = ci + y * 2 * 32, r1 = r0 + 32;
      const pr = po + (y + 1) * 18 + 1;
      for (let xx = 0; xx < 16; xx++) {
        const x2 = xx * 2;
        const m0 = c1Buf[r0 + x2] > c1Buf[r0 + x2 + 1] ? c1Buf[r0 + x2] : c1Buf[r0 + x2 + 1];
        const m1 = c1Buf[r1 + x2] > c1Buf[r1 + x2 + 1] ? c1Buf[r1 + x2] : c1Buf[r1 + x2 + 1];
        p1Pad[pr + xx] = m0 > m1 ? m0 : m1;
      }
    }
  }

  // DWConv2 (C1 ch, 16x16)
  const d2Buf = sc.d2;
  for (let c = 0; c < C1; c++) {
    const pi = c * 324, co = c * 256, ko = c * 9;
    const k0 = dw2W[ko], k1 = dw2W[ko + 1], k2 = dw2W[ko + 2],
          k3 = dw2W[ko + 3], k4 = dw2W[ko + 4], k5 = dw2W[ko + 5],
          k6 = dw2W[ko + 6], k7 = dw2W[ko + 7], k8 = dw2W[ko + 8];
    for (let y = 0; y < 16; y++) {
      const r0 = pi + y * 18, r1 = r0 + 18, r2 = r1 + 18;
      const outRow = co + y * 16;
      for (let xx = 0; xx < 16; xx++) {
        d2Buf[outRow + xx] =
          p1Pad[r0 + xx] * k0 + p1Pad[r0 + xx + 1] * k1 + p1Pad[r0 + xx + 2] * k2 +
          p1Pad[r1 + xx] * k3 + p1Pad[r1 + xx + 1] * k4 + p1Pad[r1 + xx + 2] * k5 +
          p1Pad[r2 + xx] * k6 + p1Pad[r2 + xx + 1] * k7 + p1Pad[r2 + xx + 2] * k8;
      }
    }
  }

  // PWConv2 (C1 -> C2, 1x1) + bias + ReLU
  const c2Buf = sc.c2;
  for (let oc = 0; oc < C2; oc++) {
    const co = oc * 256, wo = oc * C1, bias = b2[oc];
    for (let i = 0; i < 256; i++) {
      let s = bias;
      for (let ic = 0; ic < C1; ic++) s += d2Buf[ic * 256 + i] * pw2W[wo + ic];
      c2Buf[co + i] = s > 0 ? s : 0;
    }
  }

  // MaxPool2 (16x16 -> 8x8 into padded 10x10)
  const p2Pad = sc.p2Pad;
  for (let c = 0; c < C2; c++) {
    const ci = c * 256, po = c * 100;
    for (let y = 0; y < 8; y++) {
      const r0 = ci + y * 2 * 16, r1 = r0 + 16;
      const pr = po + (y + 1) * 10 + 1;
      for (let xx = 0; xx < 8; xx++) {
        const x2 = xx * 2;
        const m0 = c2Buf[r0 + x2] > c2Buf[r0 + x2 + 1] ? c2Buf[r0 + x2] : c2Buf[r0 + x2 + 1];
        const m1 = c2Buf[r1 + x2] > c2Buf[r1 + x2 + 1] ? c2Buf[r1 + x2] : c2Buf[r1 + x2 + 1];
        p2Pad[pr + xx] = m0 > m1 ? m0 : m1;
      }
    }
  }

  // DWConv3 (C2 ch, 8x8)
  const d3Buf = sc.d3;
  for (let c = 0; c < C2; c++) {
    const pi = c * 100, co = c * 64, ko = c * 9;
    const k0 = dw3W[ko], k1 = dw3W[ko + 1], k2 = dw3W[ko + 2],
          k3 = dw3W[ko + 3], k4 = dw3W[ko + 4], k5 = dw3W[ko + 5],
          k6 = dw3W[ko + 6], k7 = dw3W[ko + 7], k8 = dw3W[ko + 8];
    for (let y = 0; y < 8; y++) {
      const r0 = pi + y * 10, r1 = r0 + 10, r2 = r1 + 10;
      const outRow = co + y * 8;
      for (let xx = 0; xx < 8; xx++) {
        d3Buf[outRow + xx] =
          p2Pad[r0 + xx] * k0 + p2Pad[r0 + xx + 1] * k1 + p2Pad[r0 + xx + 2] * k2 +
          p2Pad[r1 + xx] * k3 + p2Pad[r1 + xx + 1] * k4 + p2Pad[r1 + xx + 2] * k5 +
          p2Pad[r2 + xx] * k6 + p2Pad[r2 + xx + 1] * k7 + p2Pad[r2 + xx + 2] * k8;
      }
    }
  }

  // PWConv3 (C2 -> C3, 1x1) + bias + ReLU
  const c3Buf = sc.c3;
  for (let oc = 0; oc < C3; oc++) {
    const co = oc * 64, wo = oc * C2, bias = b3[oc];
    for (let i = 0; i < 64; i++) {
      let s = bias;
      for (let ic = 0; ic < C2; ic++) s += d3Buf[ic * 64 + i] * pw3W[wo + ic];
      c3Buf[co + i] = s > 0 ? s : 0;
    }
  }

  // MaxPool3 (8x8 -> 4x4, pooledDim = C3*16)
  const p3Buf = sc.p3;
  for (let c = 0; c < C3; c++) {
    const ci = c * 64, po = c * 16;
    for (let y = 0; y < 4; y++) {
      const r0 = ci + y * 2 * 8, r1 = r0 + 8;
      const pr = po + y * 4;
      for (let xx = 0; xx < 4; xx++) {
        const x2 = xx * 2;
        const m0 = c3Buf[r0 + x2] > c3Buf[r0 + x2 + 1] ? c3Buf[r0 + x2] : c3Buf[r0 + x2 + 1];
        const m1 = c3Buf[r1 + x2] > c3Buf[r1 + x2 + 1] ? c3Buf[r1 + x2] : c3Buf[r1 + x2 + 1];
        p3Buf[pr + xx] = m0 > m1 ? m0 : m1;
      }
    }
  }

  // FC1: pooledDim -> hiddenDim + ReLU
  for (let j = 0; j < hiddenDim; j++) {
    let s = fc1b[j];
    const row = j * pooledDim;
    for (let i = 0; i < pooledDim; i++) {
      const v = p3Buf[i];
      if (v !== 0) s += v * fc1W[row + i];
    }
    outHidden[j] = s > 0 ? s : 0;
  }
}

export function runCnnInference(
  input64x64: Float32Array,
  weights: DecodedCnnWeights
): CnnInferenceResult {
  const sc = createForwardScratch(weights.c1Channels, weights.c2Channels, weights.c3Channels);
  const hiddenActivations = new Float32Array(weights.hiddenDim);
  forwardCnnBackbone(input64x64, 0, weights, sc, hiddenActivations);

  const C = weights.numClasses;
  const H = weights.hiddenDim;
  const logits = new Float64Array(C);
  const probabilities = new Float64Array(C);

  let maxLogit = -Infinity;
  for (let k = 0; k < C; k++) {
    let s = weights.headb[k];
    const row = k * H;
    for (let j = 0; j < H; j++) {
      const hj = hiddenActivations[j];
      if (hj !== 0) s += hj * weights.headW[row + j];
    }
    logits[k] = s;
    if (s > maxLogit) maxLogit = s;
  }

  let sumExp = 0;
  for (let k = 0; k < C; k++) {
    const e = Math.exp(logits[k] - maxLogit);
    probabilities[k] = e;
    sumExp += e;
  }

  let top1 = 0;
  let bestProb = -1;
  for (let k = 0; k < C; k++) {
    probabilities[k] /= sumExp;
    if (probabilities[k] > bestProb) {
      bestProb = probabilities[k];
      top1 = k;
    }
  }

  const getClassContributions = (targetClass: number): CnnSynapseContribution[] => {
    const row = targetClass * H;
    const list: CnnSynapseContribution[] = [];
    for (let j = 0; j < H; j++) {
      const act = hiddenActivations[j];
      const w = weights.headW[row + j];
      list.push({
        neuronIdx: j,
        activation: act,
        weight: w,
        contribution: act * w,
      });
    }
    list.sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));
    return list.slice(0, 10);
  };

  return {
    top1,
    confidence: bestProb,
    isOod: top1 === CNN_OOD_CLASS,
    oodProbability: probabilities[CNN_OOD_CLASS] ?? 0,
    logits,
    probabilities,
    hiddenActivations,
    conv1Maps: new Float32Array(sc.c1),
    conv3Maps: new Float32Array(sc.c3),
    pooledFeatures: new Float32Array(sc.p3),
    getClassContributions,
  };
}
