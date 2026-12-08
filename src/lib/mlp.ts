export interface EncodedLayer {
  name: string;
  shape: number[];
  dtype: 'float32';
  data_b64: string;
}

export interface WeightsPayload {
  format: string;
  stateId: string;
  architecture: {
    type: string;
    layers: number[];
    hiddenActivation: string;
    outputActivation: string;
    parameterCount: number;
    outputSynapses: number;
  };
  layers: {
    W1: EncodedLayer;
    b1: EncodedLayer;
    W2: EncodedLayer;
    b2: EncodedLayer;
  };
}

export interface DecodedWeights {
  stateId: string;
  W1: Float32Array; // [64, 784]
  b1: Float32Array; // [64]
  W2: Float32Array; // [10, 64]
  b2: Float32Array; // [10]
}

export interface SynapseContribution {
  neuronIdx: number;
  activation: number;
  weight: number;
  contribution: number;
}

export interface InferenceResult {
  top1: number;
  confidence: number;
  logits: Float64Array;
  probabilities: Float64Array;
  hiddenActivations: Float32Array; // [64]
  getClassContributions: (targetClass: number) => SynapseContribution[];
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

export function decodeWeightsPayload(payload: WeightsPayload): DecodedWeights {
  return {
    stateId: payload.stateId,
    W1: decodeFloat32Base64(payload.layers.W1.data_b64),
    b1: decodeFloat32Base64(payload.layers.b1.data_b64),
    W2: decodeFloat32Base64(payload.layers.W2.data_b64),
    b2: decodeFloat32Base64(payload.layers.b2.data_b64),
  };
}

export function runMlpInference(
  input28x28: Float32Array,
  weights: DecodedWeights
): InferenceResult {
  const INPUT_DIM = 784;
  const HIDDEN_DIM = 64;
  const NUM_CLASSES = 10;

  const { W1, b1, W2, b2 } = weights;
  const hiddenActivations = new Float32Array(HIDDEN_DIM);
  const logits = new Float64Array(NUM_CLASSES);
  const probabilities = new Float64Array(NUM_CLASSES);

  for (let j = 0; j < HIDDEN_DIM; j++) {
    let sum = b1[j];
    const row = j * INPUT_DIM;
    for (let i = 0; i < INPUT_DIM; i++) {
      const xi = input28x28[i];
      if (xi !== 0) {
        sum += xi * W1[row + i];
      }
    }
    hiddenActivations[j] = sum > 0 ? sum : 0;
  }

  let maxLogit = -Infinity;
  for (let k = 0; k < NUM_CLASSES; k++) {
    let sum = b2[k];
    const row = k * HIDDEN_DIM;
    for (let j = 0; j < HIDDEN_DIM; j++) {
      const hj = hiddenActivations[j];
      if (hj !== 0) {
        sum += hj * W2[row + j];
      }
    }
    logits[k] = sum;
    if (sum > maxLogit) maxLogit = sum;
  }

  let sumExp = 0;
  for (let k = 0; k < NUM_CLASSES; k++) {
    const e = Math.exp(logits[k] - maxLogit);
    probabilities[k] = e;
    sumExp += e;
  }

  let top1 = 0;
  let bestProb = -1;
  for (let k = 0; k < NUM_CLASSES; k++) {
    probabilities[k] /= sumExp;
    if (probabilities[k] > bestProb) {
      bestProb = probabilities[k];
      top1 = k;
    }
  }

  const getClassContributions = (targetClass: number): SynapseContribution[] => {
    const row = targetClass * HIDDEN_DIM;
    const list: SynapseContribution[] = [];
    for (let j = 0; j < HIDDEN_DIM; j++) {
      const act = hiddenActivations[j];
      const w = W2[row + j];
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
    logits,
    probabilities,
    hiddenActivations,
    getClassContributions,
  };
}
