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
  const sc = createForwardScratch(w.c1Channels, w.c2Channels, w.c3Channels);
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
  const results = JSON.parse(fs.readFileSync(path.join(root, 'results_v3.json'), 'utf-8'));
  const repairR = JSON.parse(
    fs.readFileSync(path.join(root, 'experiment_v3', 'repair_r_results.json'), 'utf-8')
  );
  const checkpoint = JSON.parse(fs.readFileSync(path.join(root, 'train_v3', 'checkpoint_v3_reference.json'), 'utf-8'));
  const oldManifest = JSON.parse(fs.readFileSync(path.join(root, 'public', 'manifest.json'), 'utf-8'));

  const slotOrderMap: Record<string, number> = {
    baseline: 1,
    exp_llm_direct: 2,
    exp_llm_interactive: 3,
    exp_llm_interactive_plus: 4,
    exp_cwsr: 5,
    exp_growth: 6,
    exp_sgd: 7,
  };
  if (repairR?.models && typeof repairR.models === 'object') {
    for (const [mId, entry] of Object.entries<any>(repairR.models)) {
      if (entry && slotOrderMap[mId] !== undefined) {
        entry.slotOrder = slotOrderMap[mId];
      }
    }
  }

  const mergedResults = {
    ...results,
    schemaVersion: '3.2',
    generatedAt: new Date().toISOString(),
    repairRChallenge: repairR,
  };
  fs.writeFileSync(path.join(root, 'results_v3.json'), JSON.stringify(mergedResults, null, 2));
  fs.writeFileSync(path.join(root, 'public', 'results.json'), JSON.stringify(mergedResults, null, 2));
  fs.writeFileSync(path.join(root, 'results.json'), JSON.stringify(mergedResults, null, 2));

  const testClean28 = readIdxImages(path.join(root, 'data', 'raw', 't10k-images-idx3-ubyte.gz'));
  const testCleanY = readIdxLabels(path.join(root, 'data', 'raw', 't10k-labels-idx1-ubyte.gz'));
  const testClean64 = new Float32Array(10000 * 4096);
  for (let i = 0; i < 10000; i++) upsample28To64(testClean28, i * 784, testClean64, i * 4096);

  const baseBytes = fs.readFileSync(path.join(root, 'public', 'weights', 'v3_reference_cnn.json'));
  const basePayload = JSON.parse(baseBytes.toString('utf-8')) as CnnWeightsPayload;
  const baseW = decodeCnnWeightsPayload(basePayload);
  const baseTestEval = evaluateCleanTestCnn(baseW, testClean64, testCleanY);

  function computeInferenceFlops(w: DecodedCnnWeights): number {
    const conv1Macs = 32 * 32 * w.c1Channels * 9;
    const dw2Macs = 16 * 16 * w.c1Channels * 9;
    const pw2Macs = 16 * 16 * w.c2Channels * w.c1Channels;
    const dw3Macs = 8 * 8 * w.c2Channels * 9;
    const pw3Macs = 8 * 8 * w.c3Channels * w.c2Channels;
    const fc1Macs = w.pooledDim * w.hiddenDim;
    const headMacs = w.hiddenDim * w.numClasses;
    const totalMacs = conv1Macs + dw2Macs + pw2Macs + dw3Macs + pw3Macs + fc1Macs + headMacs;
    const overheadOps = 32 * 32 * w.c1Channels + 16 * 16 * w.c2Channels + 8 * 8 * w.c3Channels + w.hiddenDim + w.numClasses;
    return 2 * totalMacs + overheadOps;
  }
  const inferFlopsRef = computeInferenceFlops(baseW);
  const rTrainN = repairR.split?.rTrainCount ?? 82;
  const rTestN = repairR.split?.rTestCount ?? 48;
  const totalRN = repairR.split?.totalSamples ?? (rTrainN + rTestN);
  const llmModel = repairR.tuning?.llmDirect?.modelUsed ?? 'gemini-4-hydrogen';
  const kAdd = repairR.tuning?.growth?.kAdd ?? 32;
  const sgdCfg = repairR.tuning?.sgd ?? null;
  const cwsrCfg = repairR.tuning?.cwsr ?? null;

  const stateSpecs = [
    {
      id: 'baseline',
      slotOrder: 1,
      experimentClass: 'reference' as const,
      file: 'v3_reference_cnn.json',
      labels: {
        en: '1. Base CNN',
        ru: '1. Базовая CNN',
        uk: '1. Базова CNN',
      },
      method: {
        en: 'Starting multi-domain Base CNN (77,611 params): single digits 0–9 (upright, narrow, squashed, thick/thin, slanted ±58°) + Class 10 Out of Range.',
        ru: 'Стартовая отправная сеть (77 611 весов): одиночные цифры 0–9 (прямые, узкие, сплюснутые, жирные/тонкие, наклон до ±58°) + класс 10 «Вне класса».',
        uk: 'Стартова відправна мережа (77 611 ваг): поодинокі цифри 0–9 (прямі, вузькі, сплюснуті, жирні/тонкі, нахил до ±58°) + клас 10 «Поза класом».',
      },
      wallTime: checkpoint.wallTimeSeconds,
      flops: 3 * inferFlopsRef * 67000 * checkpoint.epochsExecuted,
    },
    {
      id: 'exp_llm_direct',
      slotOrder: 2,
      experimentClass: 'expert' as const,
      file: 'v3_r_llm_direct.json',
      labels: {
        en: '2. Gemini 4 Hydrogen',
        ru: '2. Правка весов Gemini 4 Hydrogen',
        uk: '2. Правка ваг Gemini 4 Hydrogen',
      },
      method: {
        en: `Stage A1 · Direct autonomous weight-space programming by ${llmModel} (3 closed rounds, 0 SGD epochs, 0 gradient hints) on R_train neuron activation profiles.`,
        ru: `Этап A1 · Автономное безградиентное программирование весов W_head моделью ${llmModel} (3 закрытых раунда, 0 эпох SGD, без градиентных подсказок) по активациям R_train.`,
        uk: `Етап A1 · Автономне безградієнтне програмування ваг W_head моделлю ${llmModel} (3 закриті раунди, 0 епох SGD, без градієнтних підказок) за активаціями R_train.`,
      },
      wallTime: repairR.models?.exp_llm_direct?.timeSec ?? 0,
      flops: rTrainN * inferFlopsRef,
    },
    {
      id: 'exp_llm_interactive',
      slotOrder: 3,
      experimentClass: 'interactive' as const,
      file: 'v3_r_llm_interactive.json',
      labels: {
        en: '3. Interactive Gemini 4 Hydrogen',
        ru: '3. Интерактивная правка весов Gemini 4 Hydrogen',
        uk: '3. Інтерактивна правка ваг Gemini 4 Hydrogen',
      },
      method: {
        en: repairR.models?.exp_llm_interactive
          ? 'Stage A2 · Interactive Gemini 4 Hydrogen Round 1 weight-space editing (0 SGD epochs, R_test & CWSR strictly unseen), preserved untouched as Round 1 reference.'
          : 'Stage A2 · Interactive Gemini 4 Hydrogen Round 1 weight-space editing (0 SGD, strictly before CWSR and Stage B).',
        ru: repairR.models?.exp_llm_interactive
          ? 'Этап A2 · Интерактивная правка весов Gemini 4 Hydrogen (Раунд 1, 0 эпох SGD, без CWSR и R_test), сохранён эталоном Раунда 1.'
          : 'Этап A2 · Интерактивная правка весов Gemini 4 Hydrogen (Раунд 1, 0 SGD, строго до CWSR и Этапа B).',
        uk: repairR.models?.exp_llm_interactive
          ? 'Етап A2 · Інтерактивна правка ваг Gemini 4 Hydrogen (Раунд 1, 0 епох SGD, без CWSR та R_test), збережено еталоном Раунду 1.'
          : 'Етап A2 · Інтерактивна правка ваг Gemini 4 Hydrogen (Раунд 1, 0 SGD, суворо до CWSR та Етапу B).',
      },
      wallTime: repairR.models?.exp_llm_interactive?.timeSec ?? 0,
      flops: repairR.models?.exp_llm_interactive ? rTrainN * inferFlopsRef : 0,
    },
    {
      id: 'exp_llm_interactive_plus',
      slotOrder: 4,
      experimentClass: 'interactive' as const,
      file: 'v3_r_llm_interactive_plus.json',
      labels: {
        en: '4. Interactive Gemini 4 Hydrogen+',
        ru: '4. Интерактивная правка весов Gemini 4 Hydrogen+',
        uk: '4. Інтерактивна правка ваг Gemini 4 Hydrogen+',
      },
      method: {
        en: repairR.models?.exp_llm_interactive_plus
          ? 'Stage A2+ · Interactive Round 2 Plus atop Slot 3 (+24 sparse W_head edits, 0 SGD, 0 CWSR hints): unlocks bare angular 6, OOD protection, and R_train 76.8%.'
          : 'Stage A2+ · Interactive Round 2 Plus atop Slot 3 (0 SGD, strictly before CWSR and Stage B).',
        ru: repairR.models?.exp_llm_interactive_plus
          ? 'Этап A2+ · Интерактивный Раунд 2+ поверх Слота 3 (+24 правки W_head, 0 эпох SGD, без подсказок CWSR): разблокированы голая «6», OOD-защита и R_train 76,8%.'
          : 'Этап A2+ · Интерактивный Раунд 2+ поверх Слота 3 (0 SGD, строго до CWSR и Этапа B).',
        uk: repairR.models?.exp_llm_interactive_plus
          ? 'Етап A2+ · Інтерактивний Раунд 2+ поверх Слота 3 (+24 правки W_head, 0 епох SGD, без підказок CWSR): розблоковано голу «6», захист OOD і R_train 76,8%.'
          : 'Етап A2+ · Інтерактивний Раунд 2+ поверх Слота 3 (0 SGD, суворо до CWSR та Етапу B).',
      },
      wallTime: repairR.models?.exp_llm_interactive_plus?.timeSec ?? 0,
      flops: repairR.models?.exp_llm_interactive_plus ? rTrainN * inferFlopsRef : 0,
    },
    {
      id: 'exp_cwsr',
      slotOrder: 5,
      experimentClass: 'cwsr' as const,
      file: 'v3_r_cwsr.json',
      labels: {
        en: '5. CWSR Weight Repair',
        ru: '5. Правка весов CWSR',
        uk: '5. Правка ваг CWSR',
      },
      method: {
        en: cwsrCfg && repairR.models?.exp_cwsr
          ? `Stage A3 · Closed-form mathematical CWSR head repair (0 SGD epochs, ratio=${cwsrCfg.ratio}, gamma=${cwsrCfg.gamma}, boost=${cwsrCfg.boost}) on frozen 96-dim features of R_train.`
          : 'Stage A3 (deferred until after Slot 4): closed-form mathematical null-space repair CWSR (0 SGD epochs), isolated so it cannot leak hints to Interactive Rounds 1–2.',
        ru: cwsrCfg && repairR.models?.exp_cwsr
          ? `Этап A3 · Замкнутая математическая правка головы CWSR (0 эпох SGD, ratio=${cwsrCfg.ratio}, gamma=${cwsrCfg.gamma}, boost=${cwsrCfg.boost}) по 96 признакам R_train.`
          : 'Этап A3 (отложена до завершения Слота 4): замкнутая математическая правка нуль-пространства CWSR (0 SGD), изолированная ради чистоты интерактива 3–4.',
        uk: cwsrCfg && repairR.models?.exp_cwsr
          ? `Етап A3 · Замкнута математична правка голови CWSR (0 епох SGD, ratio=${cwsrCfg.ratio}, gamma=${cwsrCfg.gamma}, boost=${cwsrCfg.boost}) за 96 ознаками R_train.`
          : 'Етап A3 (відкладена до завершення Слота 4): замкнута математична правка нуль-простору CWSR (0 SGD), ізольована задля чистоти інтерактиву 3–4.',
      },
      wallTime: repairR.models?.exp_cwsr?.timeSec ?? 0,
      flops: repairR.models?.exp_cwsr ? 1850 * 96 * 96 * 4 + 96 * 96 * 96 : 0,
    },
    {
      id: 'exp_growth',
      slotOrder: 6,
      experimentClass: 'expand_ood' as const,
      file: 'v3_r_growth.json',
      labels: {
        en: repairR.models?.exp_growth ? `6. +${kAdd} Growth` : '6. +N Growth',
        ru: repairR.models?.exp_growth ? `6. Рост +${kAdd}` : '6. Рост +N',
        uk: repairR.models?.exp_growth ? `6. Ріст +${kAdd}` : '6. Ріст +N',
      },
      method: {
        en: repairR.models?.exp_growth
          ? `Stage B1 · Structural hidden-layer expansion (96 → ${96 + kAdd} ReLU neurons): base 96 neurons & conv backbone 100% frozen; +${kAdd} contrastive pooled-feature prototypes trained on R_train + replay.`
          : 'Stage B1 (awaiting Stage A review): structural hidden-layer expansion (+N ReLU prototypes atop frozen conv backbone & frozen 96 base neurons).',
        ru: repairR.models?.exp_growth
          ? `Этап B1 · Структурный рост скрытого слоя (96 → ${96 + kAdd} ReLU-нейронов): базовые 96 нейронов и свёртки 100% заморожены; обучены только +${kAdd} новых нейронов на R_train + реплей.`
          : 'Этап B1 (ожидает анализа Этапа A): структурный рост +N новых ReLU-нейронов поверх замороженных свёрток и базовых 96 нейронов.',
        uk: repairR.models?.exp_growth
          ? `Етап B1 · Структурний ріст прихованого шару (96 → ${96 + kAdd} ReLU-нейронів): базові 96 нейронів і згортки заморожені; навчено лише +${kAdd} нових нейронів на R_train + реплей.`
          : 'Етап B1 (очікує аналізу Етапу A): структурний ріст +N нових ReLU-нейронів поверх заморожених згорток і базових 96 нейронів.',
      },
      wallTime: repairR.models?.exp_growth?.timeSec ?? 0,
      flops: repairR.models?.exp_growth
        ? 3 * (768 * kAdd + kAdd * 11) * (rTrainN * 12 + 1850) * (repairR.tuning?.growth?.epochs ?? 35)
        : 0,
    },
    {
      id: 'exp_sgd',
      slotOrder: 7,
      experimentClass: 'classic' as const,
      file: 'v3_r_sgd.json',
      labels: {
        en: '7. SGD Fine-Tune',
        ru: '7. Дообучение (SGD)',
        uk: '7. Донавчання (SGD)',
      },
      method: {
        en: sgdCfg
          ? `Stage B2 · Full-network Adam/SGD fine-tuning (${sgdCfg.epochs} epochs, lr=${sgdCfg.lr}) on R_train (${rTrainN} × 12 micro-jittered) + 1,850 nominal MNIST/OOD replay atop Base CNN.`
          : 'Stage B2 (awaiting Stage A review): full-network Adam/SGD fine-tuning on R_train + nominal replay.',
        ru: sgdCfg
          ? `Этап B2 · Полное дообучение Adam/SGD (${sgdCfg.epochs} эпох, lr=${sgdCfg.lr}) на R_train (${rTrainN} × 12 аугментаций) + 1 850 примеров реплея MNIST/OOD поверх Базовой CNN.`
          : 'Этап B2 (ожидает анализа Этапа A): классическое полное дообучение Adam/SGD по всем весам на R_train + реплей.',
        uk: sgdCfg
          ? `Етап B2 · Повне донавчання Adam/SGD (${sgdCfg.epochs} епох, lr=${sgdCfg.lr}) на R_train (${rTrainN} × 12 аугментацій) + 1 850 прикладів реплею MNIST/OOD поверх Базової CNN.`
          : 'Етап B2 (очікує аналізу Етапу A): класичне повне донавчання Adam/SGD за всіма вагами на R_train + реплей.',
      },
      wallTime: repairR.models?.exp_sgd?.timeSec ?? 0,
      flops: sgdCfg ? 3 * inferFlopsRef * (rTrainN * 12 + 1850) * sgdCfg.epochs : 0,
    },
  ];

  const states = stateSpecs.map((spec) => {
    const filePath = path.join(root, 'public', 'weights', spec.file);
    const rSummary = repairR.models?.[spec.id];
    if (!rSummary || !fs.existsSync(filePath)) {
      return {
        id: spec.id,
        slotOrder: spec.slotOrder,
        experimentClass: spec.experimentClass,
        available: false,
        labels: spec.labels,
        method: spec.method,
        weightsFile: null,
        weightsSizeBytes: null,
        weightsSha256: null,
        changedWeightsCount: null,
        diff: null,
        cost: null,
        metrics: null,
      };
    }

    const bytes = fs.readFileSync(filePath);
    const sha256 = crypto.createHash('sha256').update(bytes).digest('hex');
    const decoded = decodeCnnWeightsPayload(JSON.parse(bytes.toString('utf-8')) as CnnWeightsPayload);
    const isBase = spec.id === 'baseline';
    const diff = isBase
      ? { changedWeightsCount: 0, changedSynapsesW2: [] }
      : inspectCnnHeadDiff(baseW, decoded);
    const testEval = isBase ? baseTestEval : evaluateCleanTestCnn(decoded, testClean64, testCleanY);
    const payloadRaw = JSON.parse(bytes.toString('utf-8')) as CnnWeightsPayload;

    return {
      id: spec.id,
      slotOrder: spec.slotOrder,
      experimentClass: spec.experimentClass,
      available: true,
      hiddenDim: decoded.hiddenDim,
      parameterCount: payloadRaw.architecture.parameterCount,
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
        inferenceFlopsPerSample: computeInferenceFlops(decoded),
        peakMemoryBytes: results.runtime.peakRssBytes,
      },
      domainMetrics: rSummary.domainMetrics,
      metrics: {
        mnist_val: null,
        mnist_test: testEval,
        repair_R: {
          n: rSummary.rTest.n,
          correct: rSummary.rTest.correct,
          accuracy: rSummary.rTest.accuracy,
          wilson95: rSummary.rTest.wilson95,
          loss: rSummary.rTest.loss,
          confusionMatrix: rSummary.rTest.confusionMatrix,
          perBlock: rSummary.rTest.perBlock,
          flipsFixed: rSummary.rTest.flipsFixed,
          flipsBroken: rSummary.rTest.flipsBroken,
          mcnemarP: rSummary.rTest.mcnemarP,
          rTrainAccuracy: rSummary.rTrain.accuracy,
          rTrainCorrect: rSummary.rTrain.correct,
          rTrainN: rSummary.rTrain.n,
        },
        blind_B: null,
        fonts_F: null,
      },
    };
  });

  const manifestV3 = {
    schemaVersion: '3.2',
    generatedAt: new Date().toISOString(),
    title: 'Unseen Engine · Weight-Space Lab (ATDIGIT CNN 64×64)',
    organization: 'Unseen Engine × ATDIGIT',
    dataset: {
      ...oldManifest.dataset,
      inputDimensions: [64, 64] as [number, number],
      numClasses: CNN_NUM_CLASSES,
      oodNote:
        `Per epoch: 55,000 multi-domain augmented MNIST digits + 12,000 Class-10 Out-of-Range samples. Repair Set R: ${totalRN} real-canvas postal-index samples split strictly into R_train (${rTrainN}) and held-out R_test (${rTestN}).`,
    },
    model: {
      id: 'cnn-64-11-ref3',
      architecture: {
        type: 'CNN-DS (Conv1 1→16 + DW/PW 16→32 + DW/PW 32→48 + FC1 768→96 + Head 96→11)',
        layers: [4096, 96, 11],
        hiddenActivation: 'ReLU',
        outputActivation: 'Softmax (0–9 + Out of range)',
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
        maxEpochs: checkpoint.epochsExecuted,
        earlyStoppingPatience: checkpoint.epochsExecuted,
        bestEpoch: checkpoint.bestEpoch,
        epochsExecuted: checkpoint.epochsExecuted,
        augmentation: 'Multi-domain continuous affine (narrow/squashed/±58° rot/European slanted 1/wide/shear) + dilate/erode + canvas-matched Out-of-Range inputs (Class 10)',
        normalization: 'Auto-polarity + min-stroke gate + aspect-preserving 44×44 COM inside 64×64 [0,1]',
      },
      history: checkpoint.history,
      scripts: {
        train: 'train_v3/train_cnn_ref3.ts',
        stageA: 'experiment_v3/run_stage_a_weight_programming.ts',
        experiments: 'experiment_v3/run_repair_r_slots.ts',
        sync: 'experiment_v3/sync_manifest_v3.ts',
      },
    },
    states,
  };

  fs.writeFileSync(path.join(root, 'public', 'manifest.json'), JSON.stringify(manifestV3, null, 2));
  console.log(`Synced v4.0 public/manifest.json (${states.length} slots) & public/results.json.`);
}

main();

