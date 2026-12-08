import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import crypto from 'node:crypto';
import { decodeWeightsPayload, WeightsPayload } from '../src/lib/mlp.ts';
import zlib from 'node:zlib';

const INPUT_DIM = 784;
const HIDDEN_DIM = 64;
const NUM_CLASSES = 10;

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

function evaluateCleanTest(
  w: { W1: Float32Array; b1: Float32Array; W2: Float32Array; b2: Float32Array },
  x: Float32Array,
  y: Uint8Array
) {
  const n = y.length;
  const W1T = new Float32Array(INPUT_DIM * HIDDEN_DIM);
  for (let j = 0; j < HIDDEN_DIM; j++) {
    for (let i = 0; i < INPUT_DIM; i++) W1T[i * HIDDEN_DIM + j] = w.W1[j * INPUT_DIM + i];
  }
  const h = new Float32Array(HIDDEN_DIM);
  const logits = new Float64Array(NUM_CLASSES);
  const confusionMatrix: number[][] = Array.from({ length: NUM_CLASSES }, () =>
    new Array(NUM_CLASSES).fill(0)
  );
  let correct = 0;
  let totalLoss = 0;

  for (let idx = 0; idx < n; idx++) {
    const off = idx * INPUT_DIM;
    const label = y[idx];
    h.set(w.b1);
    for (let i = 0; i < INPUT_DIM; i++) {
      const xi = x[off + i];
      if (xi !== 0) {
        const base = i * HIDDEN_DIM;
        for (let j = 0; j < HIDDEN_DIM; j++) h[j] += xi * W1T[base + j];
      }
    }
    for (let j = 0; j < HIDDEN_DIM; j++) if (h[j] < 0) h[j] = 0;

    let maxL = -Infinity;
    let pred = 0;
    for (let k = 0; k < NUM_CLASSES; k++) {
      let s = w.b2[k];
      const row = k * HIDDEN_DIM;
      for (let j = 0; j < HIDDEN_DIM; j++) s += h[j] * w.W2[row + j];
      logits[k] = s;
      if (s > maxL) {
        maxL = s;
        pred = k;
      }
    }
    let sumExp = 0;
    for (let k = 0; k < NUM_CLASSES; k++) sumExp += Math.exp(logits[k] - maxL);
    totalLoss += maxL + Math.log(sumExp) - logits[label];
    if (pred === label) correct++;
    confusionMatrix[label][pred]++;
  }

  return {
    n,
    correct,
    accuracy: correct / n,
    wilson95: wilsonCI(correct, n),
    loss: totalLoss / n,
    confusionMatrix,
  };
}

function inspectWeightDiff(
  baseW: { W1: Float32Array; b1: Float32Array; W2: Float32Array; b2: Float32Array },
  w: { W1: Float32Array; b1: Float32Array; W2: Float32Array; b2: Float32Array }
) {
  let changedWeightsCount = 0;
  const eps = 1e-6;
  for (let i = 0; i < baseW.W1.length; i++) if (Math.abs(w.W1[i] - baseW.W1[i]) > eps) changedWeightsCount++;
  for (let i = 0; i < baseW.b1.length; i++) if (Math.abs(w.b1[i] - baseW.b1[i]) > eps) changedWeightsCount++;
  for (let i = 0; i < baseW.W2.length; i++) if (Math.abs(w.W2[i] - baseW.W2[i]) > eps) changedWeightsCount++;
  for (let i = 0; i < baseW.b2.length; i++) if (Math.abs(w.b2[i] - baseW.b2[i]) > eps) changedWeightsCount++;

  const changedSynapsesW2: Array<{
    classIdx: number;
    neuronIdx: number;
    w0: number;
    wNew: number;
    dW: number;
  }> = [];
  for (let k = 0; k < NUM_CLASSES; k++) {
    for (let j = 0; j < HIDDEN_DIM; j++) {
      const idx = k * HIDDEN_DIM + j;
      const dW = w.W2[idx] - baseW.W2[idx];
      if (Math.abs(dW) > eps) {
        changedSynapsesW2.push({
          classIdx: k,
          neuronIdx: j,
          w0: Number(baseW.W2[idx].toFixed(6)),
          wNew: Number(w.W2[idx].toFixed(6)),
          dW: Number(dW.toFixed(6)),
        });
      }
    }
  }
  return { changedWeightsCount, changedSynapsesW2 };
}

function main() {
  const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
  const manifestPath = path.join(root, 'public', 'manifest.json');
  const resultsPath = path.join(root, 'results.json');
  const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf-8'));
  const results = JSON.parse(fs.readFileSync(resultsPath, 'utf-8'));

  const testX = readIdxImages(path.join(root, 'data', 'raw', 't10k-images-idx3-ubyte.gz'));
  const testY = readIdxLabels(path.join(root, 'data', 'raw', 't10k-labels-idx1-ubyte.gz'));

  const baseFile = path.join(root, 'public', 'weights', 'baseline_mlp.json');
  const baseW = decodeWeightsPayload(JSON.parse(fs.readFileSync(baseFile, 'utf-8')) as WeightsPayload);
  const baselineState = manifest.states[0];

  baselineState.labels = {
    en: 'Reference',
    ru: 'Эталонная',
    uk: 'Еталонна',
  };

  const stateSpecs = [
    {
      id: 'a1_narrow_w2',
      slotOrder: 1,
      file: 'a1_narrow_w2.json',
      labels: {
        en: 'A1: W2,b2 (narrow)',
        ru: 'A1: W2,b2 (narrow)',
        uk: 'A1: W2,b2 (narrow)',
      },
      method: {
        en: 'Output-head repair (W2, b2) on R_narrow (n=1000) + replay',
        ru: 'Ремонт выходного слоя (W2, b2) на R_narrow (n=1000) + replay',
        uk: 'Ремонт вихідного шару (W2, b2) на R_narrow (n=1000) + replay',
      },
      wallTime: results.repairGrid.narrow['1000'].A1.seed0.timeSec,
      flops: 6 * 650 * 2000 * 30,
    },
    {
      id: 'a5b_narrow_50',
      slotOrder: 2,
      file: 'a5b_narrow_50.json',
      labels: {
        en: 'A5b: 50 weights (narrow)',
        ru: 'A5b: 50 весов (narrow)',
        uk: 'A5b: 50 ваг (narrow)',
      },
      method: {
        en: 'Sparse gradient-guided repair (50 W2 synapses) on R_narrow + replay',
        ru: 'Точечный ремонт (50 синапсов W2) на R_narrow + replay',
        uk: 'Точковий ремонт (50 синапсів W2) на R_narrow + replay',
      },
      wallTime: results.a5Sparse.narrow['50'].A5b.run0.timeSec,
      flops: 6 * 50 * 2000 * 60,
    },
    {
      id: 'a2_narrow_all',
      slotOrder: 3,
      file: 'a2_narrow_all.json',
      labels: {
        en: 'A2: Fine-tune (narrow)',
        ru: 'A2: Дообучение (narrow)',
        uk: 'A2: Донавчання (narrow)',
      },
      method: {
        en: 'Full-network fine-tuning (50,890 params) on R_narrow (n=1000) + replay',
        ru: 'Полное дообучение (50 890 параметров) на R_narrow (n=1000) + replay',
        uk: 'Повне донавчання (50 890 параметрів) на R_narrow (n=1000) + replay',
      },
      wallTime: results.repairGrid.narrow['1000'].A2.seed0.timeSec,
      flops: 6 * 50890 * 2000 * 18,
    },
    {
      id: 'a1_thick_w2',
      slotOrder: 4,
      file: 'a1_thick_w2.json',
      labels: {
        en: 'A1: W2,b2 (thick)',
        ru: 'A1: W2,b2 (thick)',
        uk: 'A1: W2,b2 (thick)',
      },
      method: {
        en: 'Output-head repair (W2, b2) on R_thick (n=1000) + replay',
        ru: 'Ремонт выходного слоя (W2, b2) на R_thick (n=1000) + replay',
        uk: 'Ремонт вихідного шару (W2, b2) на R_thick (n=1000) + replay',
      },
      wallTime: results.repairGrid.thick['1000'].A1.seed0.timeSec,
      flops: 6 * 650 * 2000 * 30,
    },
    {
      id: 'a5b_thick_50',
      slotOrder: 5,
      file: 'a5b_thick_50.json',
      labels: {
        en: 'A5b: 50 weights (thick)',
        ru: 'A5b: 50 весов (thick)',
        uk: 'A5b: 50 ваг (thick)',
      },
      method: {
        en: 'Sparse gradient-guided repair (50 W2 synapses) on R_thick + replay',
        ru: 'Точечный ремонт (50 синапсов W2) на R_thick + replay',
        uk: 'Точковий ремонт (50 синапсів W2) на R_thick + replay',
      },
      wallTime: results.a5Sparse.thick['50'].A5b.run0.timeSec,
      flops: 6 * 50 * 2000 * 60,
    },
    {
      id: 'cwsr',
      slotOrder: 6,
      file: 'cwsr_narrow_eq6.json',
      labels: {
        en: 'CWSR Method',
        ru: 'Метод CWSR',
        uk: 'Метод CWSR',
      },
      method: {
        en: 'Closed-form Counterfactual Weight-Space Repair (Eq. 4+6, 0 epochs, P_⊥ null-space) on R_narrow',
        ru: 'Замкнутый аналитический ремонт CWSR (ур. 4+6, 0 эпох, проектор P_⊥) на R_narrow',
        uk: 'Замкнутий аналітичний ремонт CWSR (рівн. 4+6, 0 епох, проєктор P_⊥) на R_narrow',
      },
      wallTime: (results.cwsrBenchmark?.families?.narrow?.cwsrFullEq6?.timeMs ?? 117.21) / 1000,
      flops: 8500000,
    },
  ];

  const builtStates = stateSpecs.map((spec) => {
    const filePath = path.join(root, 'public', 'weights', spec.file);
    const bytes = fs.readFileSync(filePath);
    const sha256 = crypto.createHash('sha256').update(bytes).digest('hex');
    const decoded = decodeWeightsPayload(JSON.parse(bytes.toString('utf-8')) as WeightsPayload);
    const diff = inspectWeightDiff(baseW, decoded);
    const testEval = evaluateCleanTest(decoded, testX, testY);

    return {
      id: spec.id,
      slotOrder: spec.slotOrder,
      available: true,
      labels: spec.labels,
      method: spec.method,
      weightsFile: `/weights/${spec.file}`,
      weightsSizeBytes: bytes.length,
      weightsSha256: sha256,
      changedWeightsCount: diff.changedWeightsCount,
      diff: { changedSynapsesW2: diff.changedSynapsesW2 },
      cost: {
        wallTimeSeconds: Number(spec.wallTime.toFixed(3)),
        hardware: os.cpus()[0]?.model ?? 'CPU',
        runtime: `Node.js ${process.version}`,
        trainFlopsEstimate: spec.flops,
        inferenceFlopsPerSample: 101632,
        peakMemoryBytes: results.runtime.peakRssBytes,
      },
      metrics: {
        mnist_val: null,
        mnist_test: testEval,
        repair_R: null,
        blind_B: null,
        fonts_F: null,
      },
    };
  });

  manifest.schemaVersion = '1.2';
  manifest.generatedAt = new Date().toISOString();
  manifest.title = 'Weight-Space Repair Lab (MNIST 784→64→10 Reference)';
  manifest.states = [baselineState, ...builtStates];

  fs.writeFileSync(manifestPath, JSON.stringify(manifest, null, 2), 'utf-8');
  console.log(`Synced public/manifest.json with ${manifest.states.length} states.`);
}

main();
