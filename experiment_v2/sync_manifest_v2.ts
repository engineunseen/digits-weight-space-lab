import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import crypto from 'node:crypto';
import zlib from 'node:zlib';
import {
  CNN_NUM_CLASSES,
  createForwardScratch,
  CnnWeightsPayload,
  DecodedCnnWeights,
  decodeCnnWeightsPayload,
  forwardCnnBackbone,
} from '../src/lib/cnn64.ts';
import { upsample28To64 } from '../src/lib/preprocess64.ts';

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

function evaluateCleanTestCnn(w: DecodedCnnWeights, testX64: Float32Array, testY: Uint8Array) {
  const n = testY.length;
  const sc = createForwardScratch();
  const h = new Float32Array(w.hiddenDim);
  const logits = new Float64Array(w.numClasses);
  const confusionMatrix: number[][] = Array.from({ length: w.numClasses }, () =>
    new Array(w.numClasses).fill(0)
  );
  let correct = 0;
  let totalLoss = 0;

  for (let idx = 0; idx < n; idx++) {
    forwardCnnBackbone(testX64, idx * 4096, w, sc, h);
    let maxL = -Infinity;
    let pred = 0;
    for (let k = 0; k < w.numClasses; k++) {
      let s = w.headb[k];
      const row = k * w.hiddenDim;
      for (let j = 0; j < w.hiddenDim; j++) s += h[j] * w.headW[row + j];
      logits[k] = s;
      if (s > maxL) { maxL = s; pred = k; }
    }
    let sumExp = 0;
    for (let k = 0; k < w.numClasses; k++) sumExp += Math.exp(logits[k] - maxL);
    const label = testY[idx];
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

function inspectCnnHeadDiff(baseW: DecodedCnnWeights, w: DecodedCnnWeights) {
  const eps = 1e-6;
  let changedWeightsCount = 0;

  const countDiffArr = (a: Float32Array, b: Float32Array) => {
    const minLen = Math.min(a.length, b.length);
    for (let i = 0; i < minLen; i++) if (Math.abs(b[i] - a[i]) > eps) changedWeightsCount++;
    if (b.length > a.length) changedWeightsCount += b.length - a.length;
  };
  countDiffArr(baseW.conv1W, w.conv1W);
  countDiffArr(baseW.conv1b, w.conv1b);
  countDiffArr(baseW.dw2W, w.dw2W);
  countDiffArr(baseW.pw2W, w.pw2W);
  countDiffArr(baseW.b2, w.b2);
  countDiffArr(baseW.dw3W, w.dw3W);
  countDiffArr(baseW.pw3W, w.pw3W);
  countDiffArr(baseW.b3, w.b3);
  countDiffArr(baseW.fc1W, w.fc1W);
  countDiffArr(baseW.fc1b, w.fc1b);
  countDiffArr(baseW.headb, w.headb);

  const changedSynapsesW2: Array<{
    classIdx: number;
    neuronIdx: number;
    w0: number;
    wNew: number;
    dW: number;
  }> = [];

  for (let k = 0; k < w.numClasses; k++) {
    for (let j = 0; j < w.hiddenDim; j++) {
      const idx = k * w.hiddenDim + j;
      const wNew = w.headW[idx];
      const w0 = j < baseW.hiddenDim ? baseW.headW[k * baseW.hiddenDim + j] : 0;
      const dW = wNew - w0;
      if (Math.abs(dW) > eps) {
        changedWeightsCount++;
        changedSynapsesW2.push({
          classIdx: k,
          neuronIdx: j,
          w0: Number(w0.toFixed(6)),
          wNew: Number(wNew.toFixed(6)),
          dW: Number(dW.toFixed(6)),
        });
      }
    }
  }
  return { changedWeightsCount, changedSynapsesW2 };
}

function main() {
  const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
  const results = JSON.parse(fs.readFileSync(path.join(root, 'results_v2.json'), 'utf-8'));
  const checkpoint = JSON.parse(fs.readFileSync(path.join(root, 'train_v2', 'checkpoint_v2_baseline.json'), 'utf-8'));
  const oldManifest = JSON.parse(fs.readFileSync(path.join(root, 'public', 'manifest.json'), 'utf-8'));

  const testClean28 = readIdxImages(path.join(root, 'data', 'raw', 't10k-images-idx3-ubyte.gz'));
  const testCleanY = readIdxLabels(path.join(root, 'data', 'raw', 't10k-labels-idx1-ubyte.gz'));
  const testClean64 = new Float32Array(10000 * 4096);
  for (let i = 0; i < 10000; i++) upsample28To64(testClean28, i * 784, testClean64, i * 4096);

  const baseBytes = fs.readFileSync(path.join(root, 'public', 'weights', 'v2_baseline_cnn.json'));
  const basePayload = JSON.parse(baseBytes.toString('utf-8')) as CnnWeightsPayload;
  const baseW = decodeCnnWeightsPayload(basePayload);
  const baseTestEval = evaluateCleanTestCnn(baseW, testClean64, testCleanY);

  const stateSpecs = [
    {
      id: 'baseline',
      slotOrder: 0,
      experimentClass: 'reference' as const,
      file: 'v2_baseline_cnn.json',
      labels: { en: 'Reference CNN (A0)', ru: 'Эталонный CNN (A0)', uk: 'Еталонний CNN (A0)' },
      method: {
        en: 'Reference Depthwise-Separable CNN (64×64, 11 classes: 0–9 + OOD) trained on clean MNIST + noise',
        ru: 'Эталонный свёрточный CNN-DS (64×64, 11 классов: 0–9 + OOD), обучен на чистом MNIST + шум',
        uk: 'Еталонний згортковий CNN-DS (64×64, 11 класів: 0–9 + OOD), навчений на чистому MNIST + шум',
      },
      wallTime: checkpoint.wallTimeSeconds,
      flops: 6 * 35103 * 58000 * 4,
    },
    {
      id: 'a1_narrow_head',
      slotOrder: 1,
      experimentClass: 'classic' as const,
      file: 'v2_a1_narrow_head.json',
      labels: { en: 'Classic: A1 Head (narrow)', ru: 'Классика: A1 Голова (narrow)', uk: 'Класика: A1 Голова (narrow)' },
      method: {
        en: 'Head-only repair (W_head, b_head, 715 params) on R_narrow + replay',
        ru: 'Ремонт выходной головы (W_head, b_head, 715 весов) на R_narrow + replay',
        uk: 'Ремонт вихідної голови (W_head, b_head, 715 ваг) на R_narrow + replay',
      },
      wallTime: results.classicRepair.narrow.A1.timeSec,
      flops: 6 * 715 * 2150 * 25,
    },
    {
      id: 'a2_narrow_full',
      slotOrder: 2,
      experimentClass: 'classic' as const,
      file: 'v2_a2_narrow_full.json',
      labels: { en: 'Classic: A2 Full CNN (narrow)', ru: 'Классика: A2 Полный CNN (narrow)', uk: 'Класика: A2 Повний CNN (narrow)' },
      method: {
        en: 'Full CNN fine-tuning (35,103 params) on R_narrow + replay',
        ru: 'Полное дообучение CNN (35 103 весов) на R_narrow + replay',
        uk: 'Повне донавчання CNN (35 103 ваг) на R_narrow + replay',
      },
      wallTime: results.classicRepair.narrow.A2.timeSec,
      flops: 6 * 35103 * 2150 * 3,
    },
    {
      id: 'a5b_narrow_50',
      slotOrder: 3,
      experimentClass: 'expert' as const,
      file: 'v2_a5b_narrow_50.json',
      labels: { en: 'Expert: A5b 50 weights (narrow)', ru: 'Эксперт: A5b 50 весов (narrow)', uk: 'Експерт: A5b 50 ваг (narrow)' },
      method: {
        en: 'Sparse gradient-guided selection (50 head synapses) on R_narrow + replay',
        ru: 'Точечный отбор градиентной важности (50 синапсов головы) на R_narrow + replay',
        uk: 'Точковий відбір градієнтної важливості (50 синапсів голови) на R_narrow + replay',
      },
      wallTime: results.sparseExpertA5.narrow.timeSec,
      flops: 6 * 50 * 2150 * 40,
    },
    {
      id: 'cwsr_narrow',
      slotOrder: 4,
      experimentClass: 'cwsr' as const,
      file: 'v2_cwsr_narrow.json',
      labels: { en: 'Math: CWSR (narrow)', ru: 'Математика: CWSR (narrow)', uk: 'Математика: CWSR (narrow)' },
      method: {
        en: 'Closed-form CWSR Eq. 6 (0 SGD epochs, P_⊥ null-space projection) on R_narrow',
        ru: 'Замкнутая формула CWSR Eq. 6 (0 эпох SGD, проектор P_⊥) на R_narrow',
        uk: 'Замкнута формула CWSR Eq. 6 (0 епох SGD, проєктор P_⊥) на R_narrow',
      },
      wallTime: results.cwsrResults.narrow.cwsrFullEq6.timeMs / 1000,
      flops: 9000000,
    },
    {
      id: 'cwsr_rot45',
      slotOrder: 5,
      experimentClass: 'cwsr' as const,
      file: 'v2_cwsr_rot45.json',
      labels: { en: 'Math: CWSR (rot45)', ru: 'Математика: CWSR (rot45)', uk: 'Математика: CWSR (rot45)' },
      method: {
        en: 'Closed-form CWSR Eq. 6 (0 SGD epochs, P_⊥ null-space projection) on R_rot45',
        ru: 'Замкнутая формула CWSR Eq. 6 (0 эпох SGD, проектор P_⊥) на R_rot45',
        uk: 'Замкнута формула CWSR Eq. 6 (0 епох SGD, проєктор P_⊥) на R_rot45',
      },
      wallTime: results.cwsrResults.rot45.cwsrFullEq6.timeMs / 1000,
      flops: 9000000,
    },
    {
      id: 'a6_rot90_proto',
      slotOrder: 6,
      experimentClass: 'expand_ood' as const,
      file: 'v2_a6_rot90_proto.json',
      labels: { en: 'Expand: A6 +16 (rot90)', ru: 'Расшир.: A6 +16 (rot90)', uk: 'Розшир.: A6 +16 (rot90)' },
      method: {
        en: 'Hidden layer expansion (+16 prototype neurons, h=80) for rot90 + replay',
        ru: 'Расширение скрытого слоя (+16 прототип-нейронов, h=80) под rot90 + replay',
        uk: 'Розширення прихованого шару (+16 прототип-нейронів, h=80) під rot90 + replay',
      },
      wallTime: results.a6Expand.rot90_proto_16.timeSec,
      flops: 6 * 8384 * 2150 * 30,
    },
  ];

  const states = stateSpecs.map((spec) => {
    const filePath = path.join(root, 'public', 'weights', spec.file);
    const bytes = fs.readFileSync(filePath);
    const sha256 = crypto.createHash('sha256').update(bytes).digest('hex');
    const decoded = decodeCnnWeightsPayload(JSON.parse(bytes.toString('utf-8')) as CnnWeightsPayload);
    const isBase = spec.id === 'baseline';
    const diff = isBase
      ? { changedWeightsCount: 0, changedSynapsesW2: [] }
      : inspectCnnHeadDiff(baseW, decoded);
    const testEval = isBase ? baseTestEval : evaluateCleanTestCnn(decoded, testClean64, testCleanY);

    return {
      id: spec.id,
      slotOrder: spec.slotOrder,
      experimentClass: spec.experimentClass,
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
        inferenceFlopsPerSample: 1250000,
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

  const manifestV2 = {
    schemaVersion: '2.0',
    generatedAt: new Date().toISOString(),
    title: 'Weight-Space Repair Lab 2.0 (CNN 64×64 · 11 Classes)',
    organization: 'Unseen Engine / ATDIGIT',
    dataset: {
      ...oldManifest.dataset,
      inputDimensions: [64, 64] as [number, number],
      numClasses: CNN_NUM_CLASSES,
      oodNote: '3,000 synthetic noise/line OOD samples included as Class 10 (Not a digit); scribbles & Fashion-MNIST held out blind.',
    },
    model: {
      id: 'cnn-64-11',
      architecture: {
        type: 'CNN-DS (Conv1 1→12 + DW/PW 12→24 + DW/PW 24→32 + FC1 512→64 + Head 64→11)',
        layers: [4096, 64, 11],
        hiddenActivation: 'ReLU',
        outputActivation: 'Softmax (0–9 + Not a digit)',
        parameterCount: basePayload.architecture.parameterCount,
        breakdown: {
          convBackbone:
            baseW.conv1W.length +
            baseW.conv1b.length +
            baseW.dw2W.length +
            baseW.pw2W.length +
            baseW.b2.length +
            baseW.dw3W.length +
            baseW.pw3W.length +
            baseW.b3.length,
          fc1: baseW.fc1W.length + baseW.fc1b.length,
          head: baseW.headW.length + baseW.headb.length,
        },
        outputSynapses: baseW.headW.length,
      },
      seed: 42,
      trainingRecipe: {
        optimizer: 'Adam',
        learningRate: 0.002,
        batchSize: 64,
        weightDecay: 0.0001,
        maxEpochs: 4,
        earlyStoppingPatience: 4,
        bestEpoch: checkpoint.bestEpoch,
        epochsExecuted: checkpoint.epochsExecuted,
        augmentation: 'None on clean digits (+3,000 noise OOD as class 10)',
        normalization: 'Auto-polarity + min-stroke gate + 44×44 center-of-mass inside 64×64 [0,1]',
      },
      history: checkpoint.history,
      scripts: {
        train: 'train_v2/train_cnn64.ts',
        experiments: 'experiment_v2/run_cnn_experiments.ts',
        sync: 'experiment_v2/sync_manifest_v2.ts',
      },
    },
    states,
  };

  fs.writeFileSync(path.join(root, 'public', 'manifest.json'), JSON.stringify(manifestV2, null, 2));
  fs.writeFileSync(path.join(root, 'public', 'results.json'), JSON.stringify(results, null, 2));
  fs.writeFileSync(path.join(root, 'results.json'), JSON.stringify(results, null, 2));
  console.log(`Synced Stand 2.0 public/manifest.json (${states.length} states) and public/results.json.`);
}

main();
