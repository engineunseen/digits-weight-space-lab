import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import zlib from 'node:zlib';

const SEED = 42;
const INPUT_DIM = 784;
const HIDDEN_DIM = 64;
const NUM_CLASSES = 10;
const TRAIN_COUNT = 55000;
const VAL_COUNT = 5000;
const BATCH_SIZE = 128;
const LR = 1e-3;
const WEIGHT_DECAY = 1e-4;
const MAX_EPOCHS = 30;
const PATIENCE = 5;
const BETA1 = 0.9;
const BETA2 = 0.999;
const EPS = 1e-8;

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussianRandom(rng: () => number): number {
  let u = 0;
  let v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

function readIdxImages(gzPath: string): { count: number; rows: number; cols: number; data: Float32Array } {
  const gz = fs.readFileSync(gzPath);
  const buf = zlib.gunzipSync(gz);
  const magic = buf.readUInt32BE(0);
  if (magic !== 2051) throw new Error(`Invalid image magic ${magic} in ${gzPath}`);
  const count = buf.readUInt32BE(4);
  const rows = buf.readUInt32BE(8);
  const cols = buf.readUInt32BE(12);
  const pixels = count * rows * cols;
  const data = new Float32Array(pixels);
  for (let i = 0; i < pixels; i++) {
    data[i] = buf[16 + i] / 255.0;
  }
  return { count, rows, cols, data };
}

function readIdxLabels(gzPath: string): Uint8Array {
  const gz = fs.readFileSync(gzPath);
  const buf = zlib.gunzipSync(gz);
  const magic = buf.readUInt32BE(0);
  if (magic !== 2049) throw new Error(`Invalid label magic ${magic} in ${gzPath}`);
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

interface ModelWeights {
  W1: Float32Array; // [64, 784]
  b1: Float32Array; // [64]
  W2: Float32Array; // [10, 64]
  b2: Float32Array; // [10]
}

function cloneWeights(w: ModelWeights): ModelWeights {
  return {
    W1: new Float32Array(w.W1),
    b1: new Float32Array(w.b1),
    W2: new Float32Array(w.W2),
    b2: new Float32Array(w.b2),
  };
}

function evaluateSplit(
  weights: ModelWeights,
  images: Float32Array,
  labels: Uint8Array,
  indices: Int32Array
): {
  n: number;
  correct: number;
  accuracy: number;
  wilson95: [number, number];
  loss: number;
  confusionMatrix: number[][];
} {
  const { W1, b1, W2, b2 } = weights;
  const h = new Float32Array(HIDDEN_DIM);
  const logits = new Float64Array(NUM_CLASSES);
  const confusionMatrix: number[][] = Array.from({ length: NUM_CLASSES }, () =>
    new Array(NUM_CLASSES).fill(0)
  );
  let correct = 0;
  let totalLoss = 0;

  for (let idxPos = 0; idxPos < indices.length; idxPos++) {
    const sampleIdx = indices[idxPos];
    const xOffset = sampleIdx * INPUT_DIM;
    const y = labels[sampleIdx];

    for (let j = 0; j < HIDDEN_DIM; j++) {
      let sum = b1[j];
      const wRow = j * INPUT_DIM;
      for (let i = 0; i < INPUT_DIM; i++) {
        const xi = images[xOffset + i];
        if (xi !== 0) {
          sum += xi * W1[wRow + i];
        }
      }
      h[j] = sum > 0 ? sum : 0;
    }

    let maxLogit = -Infinity;
    for (let k = 0; k < NUM_CLASSES; k++) {
      let sum = b2[k];
      const wRow = k * HIDDEN_DIM;
      for (let j = 0; j < HIDDEN_DIM; j++) {
        const hj = h[j];
        if (hj !== 0) {
          sum += hj * W2[wRow + j];
        }
      }
      logits[k] = sum;
      if (sum > maxLogit) maxLogit = sum;
    }

    let sumExp = 0;
    for (let k = 0; k < NUM_CLASSES; k++) {
      sumExp += Math.exp(logits[k] - maxLogit);
    }
    const logSumExp = maxLogit + Math.log(sumExp);
    totalLoss += logSumExp - logits[y];

    let pred = 0;
    let bestVal = logits[0];
    for (let k = 1; k < NUM_CLASSES; k++) {
      if (logits[k] > bestVal) {
        bestVal = logits[k];
        pred = k;
      }
    }
    if (pred === y) correct++;
    confusionMatrix[y][pred]++;
  }

  const n = indices.length;
  return {
    n,
    correct,
    accuracy: correct / n,
    wilson95: wilsonCI(correct, n),
    loss: totalLoss / n,
    confusionMatrix,
  };
}

function main() {
  const startTime = performance.now();
  const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
  const rawDir = path.join(root, 'data', 'raw');

  console.log('Loading MNIST IDX files...');
  const trainAllImages = readIdxImages(path.join(rawDir, 'train-images-idx3-ubyte.gz'));
  const trainAllLabels = readIdxLabels(path.join(rawDir, 'train-labels-idx1-ubyte.gz'));
  const testImages = readIdxImages(path.join(rawDir, 't10k-images-idx3-ubyte.gz'));
  const testLabels = readIdxLabels(path.join(rawDir, 't10k-labels-idx1-ubyte.gz'));

  if (trainAllImages.count !== 60000 || testImages.count !== 10000) {
    throw new Error('Unexpected MNIST sample counts');
  }

  const rng = mulberry32(SEED);

  // Deterministic 55,000 train / 5,000 val split
  const perm = new Int32Array(60000);
  for (let i = 0; i < 60000; i++) perm[i] = i;
  for (let i = 59999; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = perm[i];
    perm[i] = perm[j];
    perm[j] = tmp;
  }
  const trainIndices = perm.slice(0, TRAIN_COUNT);
  const valIndices = perm.slice(TRAIN_COUNT, TRAIN_COUNT + VAL_COUNT);
  const testIndices = new Int32Array(10000);
  for (let i = 0; i < 10000; i++) testIndices[i] = i;

  // Initialize weights: Kaiming normal for W1 (ReLU), Xavier normal for W2
  const weights: ModelWeights = {
    W1: new Float32Array(HIDDEN_DIM * INPUT_DIM),
    b1: new Float32Array(HIDDEN_DIM),
    W2: new Float32Array(NUM_CLASSES * HIDDEN_DIM),
    b2: new Float32Array(NUM_CLASSES),
  };

  const std1 = Math.sqrt(2.0 / INPUT_DIM);
  for (let i = 0; i < weights.W1.length; i++) {
    weights.W1[i] = gaussianRandom(rng) * std1;
  }
  const std2 = Math.sqrt(1.0 / HIDDEN_DIM);
  for (let i = 0; i < weights.W2.length; i++) {
    weights.W2[i] = gaussianRandom(rng) * std2;
  }

  // Adam state
  const mW1 = new Float32Array(weights.W1.length);
  const vW1 = new Float32Array(weights.W1.length);
  const mb1 = new Float32Array(weights.b1.length);
  const vb1 = new Float32Array(weights.b1.length);
  const mW2 = new Float32Array(weights.W2.length);
  const vW2 = new Float32Array(weights.W2.length);
  const mb2 = new Float32Array(weights.b2.length);
  const vb2 = new Float32Array(weights.b2.length);

  // Gradients
  const gW1 = new Float32Array(weights.W1.length);
  const gb1 = new Float32Array(weights.b1.length);
  const gW2 = new Float32Array(weights.W2.length);
  const gb2 = new Float32Array(weights.b2.length);

  // Scratch buffers
  const h = new Float32Array(HIDDEN_DIM);
  const logits = new Float64Array(NUM_CLASSES);
  const probs = new Float64Array(NUM_CLASSES);
  const dLogits = new Float32Array(NUM_CLASSES);
  const dh = new Float32Array(HIDDEN_DIM);

  let adamStep = 0;
  let bestValLoss = Infinity;
  let bestEpoch = 0;
  let epochsWithoutImprove = 0;
  let bestWeights = cloneWeights(weights);
  let bestValMetrics = evaluateSplit(weights, trainAllImages.data, trainAllLabels, valIndices);
  let peakRssBytes = process.memoryUsage().rss;
  const history: Array<{
    epoch: number;
    trainLoss: number;
    trainAcc: number;
    valLoss: number;
    valAcc: number;
  }> = [];

  for (let epoch = 1; epoch <= MAX_EPOCHS; epoch++) {
    // Shuffle trainIndices deterministically
    for (let i = trainIndices.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = trainIndices[i];
      trainIndices[i] = trainIndices[j];
      trainIndices[j] = tmp;
    }

    let epochLoss = 0;
    let epochCorrect = 0;

    for (let batchStart = 0; batchStart < TRAIN_COUNT; batchStart += BATCH_SIZE) {
      const batchEnd = Math.min(batchStart + BATCH_SIZE, TRAIN_COUNT);
      const bs = batchEnd - batchStart;
      const invBs = 1.0 / bs;

      gW1.fill(0);
      gb1.fill(0);
      gW2.fill(0);
      gb2.fill(0);

      for (let b = batchStart; b < batchEnd; b++) {
        const sampleIdx = trainIndices[b];
        const xOffset = sampleIdx * INPUT_DIM;
        const y = trainAllLabels[sampleIdx];

        // Forward layer 1
        for (let j = 0; j < HIDDEN_DIM; j++) {
          let sum = weights.b1[j];
          const wRow = j * INPUT_DIM;
          for (let i = 0; i < INPUT_DIM; i++) {
            const xi = trainAllImages.data[xOffset + i];
            if (xi !== 0) {
              sum += xi * weights.W1[wRow + i];
            }
          }
          h[j] = sum > 0 ? sum : 0;
        }

        // Forward layer 2
        let maxLogit = -Infinity;
        for (let k = 0; k < NUM_CLASSES; k++) {
          let sum = weights.b2[k];
          const wRow = k * HIDDEN_DIM;
          for (let j = 0; j < HIDDEN_DIM; j++) {
            const hj = h[j];
            if (hj !== 0) {
              sum += hj * weights.W2[wRow + j];
            }
          }
          logits[k] = sum;
          if (sum > maxLogit) maxLogit = sum;
        }

        let sumExp = 0;
        for (let k = 0; k < NUM_CLASSES; k++) {
          const e = Math.exp(logits[k] - maxLogit);
          probs[k] = e;
          sumExp += e;
        }

        let pred = 0;
        let bestP = -1;
        for (let k = 0; k < NUM_CLASSES; k++) {
          const p = probs[k] / sumExp;
          probs[k] = p;
          if (p > bestP) {
            bestP = p;
            pred = k;
          }
          dLogits[k] = p - (k === y ? 1 : 0);
        }
        if (pred === y) epochCorrect++;
        epochLoss += -Math.log(Math.max(probs[y], 1e-15));

        // Backward layer 2
        dh.fill(0);
        for (let k = 0; k < NUM_CLASSES; k++) {
          const dl = dLogits[k];
          gb2[k] += dl;
          const wRow = k * HIDDEN_DIM;
          for (let j = 0; j < HIDDEN_DIM; j++) {
            const hj = h[j];
            if (hj !== 0) {
              gW2[wRow + j] += dl * hj;
            }
            dh[j] += dl * weights.W2[wRow + j];
          }
        }

        // Backward layer 1 (ReLU)
        for (let j = 0; j < HIDDEN_DIM; j++) {
          if (h[j] <= 0) continue;
          const dz1 = dh[j];
          gb1[j] += dz1;
          const wRow = j * INPUT_DIM;
          for (let i = 0; i < INPUT_DIM; i++) {
            const xi = trainAllImages.data[xOffset + i];
            if (xi !== 0) {
              gW1[wRow + i] += dz1 * xi;
            }
          }
        }
      }

      // Adam update (with L2 weight decay on W1 and W2)
      adamStep++;
      const bc1 = 1 - Math.pow(BETA1, adamStep);
      const bc2 = 1 - Math.pow(BETA2, adamStep);
      const stepSize = LR * Math.sqrt(bc2) / bc1;

      for (let i = 0; i < weights.W1.length; i++) {
        const g = gW1[i] * invBs + WEIGHT_DECAY * weights.W1[i];
        const m = BETA1 * mW1[i] + (1 - BETA1) * g;
        const v = BETA2 * vW1[i] + (1 - BETA2) * g * g;
        mW1[i] = m;
        vW1[i] = v;
        weights.W1[i] -= (stepSize * m) / (Math.sqrt(v) + EPS);
      }
      for (let i = 0; i < weights.b1.length; i++) {
        const g = gb1[i] * invBs;
        const m = BETA1 * mb1[i] + (1 - BETA1) * g;
        const v = BETA2 * vb1[i] + (1 - BETA2) * g * g;
        mb1[i] = m;
        vb1[i] = v;
        weights.b1[i] -= (stepSize * m) / (Math.sqrt(v) + EPS);
      }
      for (let i = 0; i < weights.W2.length; i++) {
        const g = gW2[i] * invBs + WEIGHT_DECAY * weights.W2[i];
        const m = BETA1 * mW2[i] + (1 - BETA1) * g;
        const v = BETA2 * vW2[i] + (1 - BETA2) * g * g;
        mW2[i] = m;
        vW2[i] = v;
        weights.W2[i] -= (stepSize * m) / (Math.sqrt(v) + EPS);
      }
      for (let i = 0; i < weights.b2.length; i++) {
        const g = gb2[i] * invBs;
        const m = BETA1 * mb2[i] + (1 - BETA1) * g;
        const v = BETA2 * vb2[i] + (1 - BETA2) * g * g;
        mb2[i] = m;
        vb2[i] = v;
        weights.b2[i] -= (stepSize * m) / (Math.sqrt(v) + EPS);
      }
    }

    const valMetrics = evaluateSplit(weights, trainAllImages.data, trainAllLabels, valIndices);
    const trainLoss = epochLoss / TRAIN_COUNT;
    const trainAcc = epochCorrect / TRAIN_COUNT;
    history.push({
      epoch,
      trainLoss,
      trainAcc,
      valLoss: valMetrics.loss,
      valAcc: valMetrics.accuracy,
    });

    const rss = process.memoryUsage().rss;
    if (rss > peakRssBytes) peakRssBytes = rss;

    console.log(
      `Epoch ${String(epoch).padStart(2, '0')}: train_loss=${trainLoss.toFixed(4)} train_acc=${(trainAcc * 100).toFixed(2)}% val_loss=${valMetrics.loss.toFixed(4)} val_acc=${(valMetrics.accuracy * 100).toFixed(2)}%`
    );

    if (valMetrics.loss < bestValLoss - 1e-5) {
      bestValLoss = valMetrics.loss;
      bestEpoch = epoch;
      bestWeights = cloneWeights(weights);
      bestValMetrics = valMetrics;
      epochsWithoutImprove = 0;
    } else {
      epochsWithoutImprove++;
      if (epochsWithoutImprove >= PATIENCE) {
        console.log(`Early stopping at epoch ${epoch} (best epoch ${bestEpoch}).`);
        break;
      }
    }
  }

  // Evaluate ONCE on MNIST test set using best checkpoint
  const testMetrics = evaluateSplit(bestWeights, testImages.data, testLabels, testIndices);
  const elapsedSec = (performance.now() - startTime) / 1000;

  console.log(
    `\nFINAL TEST RESULT (epoch ${bestEpoch}): ${testMetrics.correct}/${testMetrics.n} = ${(testMetrics.accuracy * 100).toFixed(2)}% (95% Wilson CI: [${(testMetrics.wilson95[0] * 100).toFixed(2)}%, ${(testMetrics.wilson95[1] * 100).toFixed(2)}%]), loss=${testMetrics.loss.toFixed(4)}, time=${elapsedSec.toFixed(2)}s`
  );

  // FLOPs estimate: per sample forward+backward ~ 6 * (784*64 + 64*10) MACs-equiv
  const macsPerSample = INPUT_DIM * HIDDEN_DIM + HIDDEN_DIM * NUM_CLASSES;
  const epochsExecuted = history.length;
  const trainFlopsEstimate = 6 * macsPerSample * TRAIN_COUNT * epochsExecuted;
  const inferenceFlopsPerSample = 2 * macsPerSample;

  const checkpoint = {
    seed: SEED,
    architecture: {
      type: 'MLP',
      layers: [INPUT_DIM, HIDDEN_DIM, NUM_CLASSES],
      hiddenActivation: 'ReLU',
      outputActivation: 'Softmax',
      parameterCount:
        bestWeights.W1.length +
        bestWeights.b1.length +
        bestWeights.W2.length +
        bestWeights.b2.length,
      breakdown: {
        W1: bestWeights.W1.length,
        b1: bestWeights.b1.length,
        W2: bestWeights.W2.length,
        b2: bestWeights.b2.length,
      },
      outputSynapses: bestWeights.W2.length,
    },
    training: {
      trainCount: TRAIN_COUNT,
      valCount: VAL_COUNT,
      testCount: testIndices.length,
      optimizer: 'Adam',
      learningRate: LR,
      batchSize: BATCH_SIZE,
      weightDecay: WEIGHT_DECAY,
      maxEpochs: MAX_EPOCHS,
      patience: PATIENCE,
      bestEpoch,
      epochsExecuted,
      augmentation: 'none',
      runtime: `Node.js ${process.version}`,
      hardware: os.cpus()[0]?.model ?? 'CPU',
      wallTimeSeconds: Number(elapsedSec.toFixed(3)),
      trainFlopsEstimate,
      inferenceFlopsPerSample,
      peakMemoryBytes: peakRssBytes,
      history,
    },
    metrics: {
      mnist_val: bestValMetrics,
      mnist_test: testMetrics,
    },
    weightsBase64Float32: {
      W1: {
        name: 'W1',
        shape: [HIDDEN_DIM, INPUT_DIM],
        dtype: 'float32',
        data_b64: Buffer.from(bestWeights.W1.buffer).toString('base64'),
      },
      b1: {
        name: 'b1',
        shape: [HIDDEN_DIM],
        dtype: 'float32',
        data_b64: Buffer.from(bestWeights.b1.buffer).toString('base64'),
      },
      W2: {
        name: 'W2',
        shape: [NUM_CLASSES, HIDDEN_DIM],
        dtype: 'float32',
        data_b64: Buffer.from(bestWeights.W2.buffer).toString('base64'),
      },
      b2: {
        name: 'b2',
        shape: [NUM_CLASSES],
        dtype: 'float32',
        data_b64: Buffer.from(bestWeights.b2.buffer).toString('base64'),
      },
    },
  };

  const outPath = path.join(root, 'train', 'checkpoint_baseline.json');
  fs.writeFileSync(outPath, JSON.stringify(checkpoint, null, 2), 'utf-8');
  console.log(`Saved checkpoint to ${outPath}`);
}

main();
