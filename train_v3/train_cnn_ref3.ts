import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import crypto from 'node:crypto';
import {
  CNN_NUM_CLASSES,
  CNN_OOD_CLASS,
  cloneCnnWeights,
  createForwardScratch,
  CnnWeightsPayload,
  DecodedCnnWeights,
  decodeCnnWeightsPayload,
  decodeFloat32Base64,
  encodeCnnWeightsPayload,
  encodeFloat32Base64,
  forwardCnnBackbone,
} from '../src/lib/cnn64.ts';
import { upsample28To64 } from '../src/lib/preprocess64.ts';
import {
  applyDistortion64,
  generateAugmentedDigit64,
  generateOodSample64,
  mulberry32,
} from '../experiment_v2/distortions64.ts';
import {
  accumulateBackpropSingle,
  CnnAdamOptimizer,
  CnnGradBuffers,
  createCnnGradBuffers,
  createCnnTrainScratch,
  initCnnWeights,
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

function evaluateCnn(
  w: DecodedCnnWeights,
  x64: Float32Array,
  y: Uint8Array,
  count: number
): { accuracy: number; loss: number; correct: number } {
  const sc = createForwardScratch(w.c1Channels, w.c2Channels, w.c3Channels);
  const h = new Float32Array(w.hiddenDim);
  const logits = new Float64Array(w.numClasses);
  let correct = 0;
  let totalLoss = 0;

  for (let idx = 0; idx < count; idx++) {
    forwardCnnBackbone(x64, idx * 4096, w, sc, h);
    let maxL = -Infinity;
    let pred = 0;
    for (let k = 0; k < w.numClasses; k++) {
      let s = w.headb[k];
      const row = k * w.hiddenDim;
      for (let j = 0; j < w.hiddenDim; j++) s += h[j] * w.headW[row + j];
      logits[k] = s;
      if (s > maxL) {
        maxL = s;
        pred = k;
      }
    }
    let sumExp = 0;
    for (let k = 0; k < w.numClasses; k++) sumExp += Math.exp(logits[k] - maxL);
    const label = y[idx];
    totalLoss += maxL + Math.log(sumExp) - logits[label];
    if (pred === label) correct++;
  }
  return { accuracy: correct / count, loss: totalLoss / count, correct };
}

function encodeGradBuffers(g: CnnGradBuffers): Record<string, string> {
  return {
    conv1W: encodeFloat32Base64(g.conv1W),
    conv1b: encodeFloat32Base64(g.conv1b),
    dw2W: encodeFloat32Base64(g.dw2W),
    pw2W: encodeFloat32Base64(g.pw2W),
    b2: encodeFloat32Base64(g.b2),
    dw3W: encodeFloat32Base64(g.dw3W),
    pw3W: encodeFloat32Base64(g.pw3W),
    b3: encodeFloat32Base64(g.b3),
    fc1W: encodeFloat32Base64(g.fc1W),
    fc1b: encodeFloat32Base64(g.fc1b),
    headW: encodeFloat32Base64(g.headW),
    headb: encodeFloat32Base64(g.headb),
  };
}

function restoreGradBuffers(dst: CnnGradBuffers, src: Record<string, string>): void {
  dst.conv1W.set(decodeFloat32Base64(src.conv1W));
  dst.conv1b.set(decodeFloat32Base64(src.conv1b));
  dst.dw2W.set(decodeFloat32Base64(src.dw2W));
  dst.pw2W.set(decodeFloat32Base64(src.pw2W));
  dst.b2.set(decodeFloat32Base64(src.b2));
  dst.dw3W.set(decodeFloat32Base64(src.dw3W));
  dst.pw3W.set(decodeFloat32Base64(src.pw3W));
  dst.b3.set(decodeFloat32Base64(src.b3));
  dst.fc1W.set(decodeFloat32Base64(src.fc1W));
  dst.fc1b.set(decodeFloat32Base64(src.fc1b));
  dst.headW.set(decodeFloat32Base64(src.headW));
  dst.headb.set(decodeFloat32Base64(src.headb));
}

function main() {
  const args = process.argv.slice(2);
  const startEpochArg = args.find((a) => a.startsWith('--start='));
  const endEpochArg = args.find((a) => a.startsWith('--end='));
  const startEpoch = startEpochArg ? Number(startEpochArg.split('=')[1]) : 1;
  const endEpoch = endEpochArg ? Number(endEpochArg.split('=')[1]) : 4;

  const tStart = performance.now();
  const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
  fs.mkdirSync(path.join(root, 'train_v3'), { recursive: true });
  const rawDir = path.join(root, 'data', 'raw');

  console.log(`[Stand 3.0 Reference CNN 16->32->48->96->11] Loading MNIST & validation suites (ep ${startEpoch}..${endEpoch})...`);
  const trainAll28 = readIdxImages(path.join(rawDir, 'train-images-idx3-ubyte.gz'));
  const trainAllY = readIdxLabels(path.join(rawDir, 'train-labels-idx1-ubyte.gz'));
  const testClean28 = readIdxImages(path.join(rawDir, 't10k-images-idx3-ubyte.gz'));
  const testCleanY = readIdxLabels(path.join(rawDir, 't10k-labels-idx1-ubyte.gz'));

  // Exact same deterministic 55k / 5k split (seed 42)
  const rngSplit = mulberry32(42);
  const perm = new Int32Array(60000);
  for (let i = 0; i < 60000; i++) perm[i] = i;
  for (let i = 59999; i > 0; i--) {
    const j = Math.floor(rngSplit() * (i + 1));
    const tmp = perm[i];
    perm[i] = perm[j];
    perm[j] = tmp;
  }

  const TRAIN_DIGITS = 55000;
  const TRAIN_OOD_SCRIBBLE = 10200;
  const TRAIN_OOD_NOISE = 1800;
  const TRAIN_OOD = TRAIN_OOD_SCRIBBLE + TRAIN_OOD_NOISE; // 12,000 OOD / epoch

  // Pre-build Validation Sets (from held-out val 5k + unseen OOD)
  const VAL_DIGITS = 2000;
  const valCleanX = new Float32Array(VAL_DIGITS * 4096);
  const valNarrowX = new Float32Array(VAL_DIGITS * 4096);
  const valSquashedX = new Float32Array(VAL_DIGITS * 4096);
  const valRot45X = new Float32Array(VAL_DIGITS * 4096);
  const valThickX = new Float32Array(VAL_DIGITS * 4096);
  const valY = new Uint8Array(VAL_DIGITS);
  const tmpUp = new Float32Array(4096);

  for (let i = 0; i < VAL_DIGITS; i++) {
    const src = perm[TRAIN_DIGITS + i];
    upsample28To64(trainAll28, src * 784, tmpUp, 0);
    valCleanX.set(tmpUp, i * 4096);
    applyDistortion64(tmpUp, 0, 'narrow', valNarrowX, i * 4096);
    applyDistortion64(tmpUp, 0, 'squashed', valSquashedX, i * 4096);
    applyDistortion64(tmpUp, 0, 'rot45', valRot45X, i * 4096);
    applyDistortion64(tmpUp, 0, 'thick', valThickX, i * 4096);
    valY[i] = trainAllY[src];
  }

  const VAL_OOD = 1000;
  const valBlindScribbleX = new Float32Array(VAL_OOD * 4096);
  const valOodY = new Uint8Array(VAL_OOD).fill(CNN_OOD_CLASS);
  const rngValOod = mulberry32(990011);
  for (let i = 0; i < VAL_OOD; i++) {
    generateOodSample64('blind_scribble', rngValOod, valBlindScribbleX, i * 4096);
  }

  const C1 = 16;
  const C2 = 32;
  const C3 = 48;
  const HIDDEN = 96;

  let w = initCnnWeights(42, HIDDEN, CNN_NUM_CLASSES, C1, C2, C3);
  const sc = createCnnTrainScratch(HIDDEN, CNN_NUM_CLASSES, C1, C2, C3);
  const grad = createCnnGradBuffers(HIDDEN, CNN_NUM_CLASSES, C1, C2, C3);
  const opt = new CnnAdamOptimizer(HIDDEN, CNN_NUM_CLASSES, C1, C2, C3);

  const totalTrain = TRAIN_DIGITS + TRAIN_OOD;
  const trainX = new Float32Array(totalTrain * 4096);
  const trainY = new Uint8Array(totalTrain);
  const order = new Int32Array(totalTrain);
  for (let i = 0; i < totalTrain; i++) order[i] = i;

  const scratchA = new Float32Array(4096);
  const scratchB = new Float32Array(4096);

  let history: Array<{
    epoch: number;
    trainLoss: number;
    trainAcc: number;
    valLoss: number;
    valAcc: number;
    valNarrowAcc: number;
    valSquashedAcc: number;
    valRot45Acc: number;
    valThickAcc: number;
    valBlindOodAcc: number;
  }> = [];
  let bestComposite = -1;
  let bestWeights = cloneCnnWeights(w, 'reference_cnn3');
  let bestEpoch = 0;
  let priorTimeSec = 0;

  const resumePath = path.join(root, 'train_v3', 'resume_v3_state.json');
  const weightsPath = path.join(root, 'public', 'weights', 'v3_reference_cnn.json');

  if (startEpoch > 1 && fs.existsSync(resumePath)) {
    const res = JSON.parse(fs.readFileSync(resumePath, 'utf-8'));
    w = decodeCnnWeightsPayload(res.currentWeights as CnnWeightsPayload);
    bestWeights = decodeCnnWeightsPayload(res.bestWeights as CnnWeightsPayload);
    bestComposite = res.bestComposite;
    bestEpoch = res.bestEpoch;
    history = res.history;
    priorTimeSec = res.elapsedSec;
    opt.step = res.optStep;
    restoreGradBuffers(opt.m, res.optM);
    restoreGradBuffers(opt.v, res.optV);
    console.log(`Resumed from epoch ${startEpoch - 1} (bestScore=${(bestComposite * 100).toFixed(2)}% @ ep ${bestEpoch}).`);
  }

  const batchSize = 64;
  for (let ep = startEpoch; ep <= endEpoch; ep++) {
    const epStart = performance.now();
    const lr =
      ep === 1 ? 0.0020 :
      ep === 2 ? 0.0014 :
      ep === 3 ? 0.00085 :
      ep === 4 ? 0.00040 : 0.00020;

    // Fresh on-the-fly multi-domain digit augmentations + fresh OOD scribbles/noise EVERY epoch
    const tGen = performance.now();
    const rngAug = mulberry32(31000 + ep * 997);
    for (let i = 0; i < TRAIN_DIGITS; i++) {
      const src = perm[i];
      generateAugmentedDigit64(trainAll28, src, trainAllY[src], rngAug, trainX, i * 4096, scratchA, scratchB);
      trainY[i] = trainAllY[src];
    }
    const rngOod = mulberry32(81000 + ep * 1301);
    for (let i = 0; i < TRAIN_OOD_SCRIBBLE; i++) {
      generateOodSample64('scribble', rngOod, trainX, (TRAIN_DIGITS + i) * 4096);
      trainY[TRAIN_DIGITS + i] = CNN_OOD_CLASS;
    }
    for (let i = 0; i < TRAIN_OOD_NOISE; i++) {
      generateOodSample64('noise', rngOod, trainX, (TRAIN_DIGITS + TRAIN_OOD_SCRIBBLE + i) * 4096);
      trainY[TRAIN_DIGITS + TRAIN_OOD_SCRIBBLE + i] = CNN_OOD_CLASS;
    }
    const genSec = (performance.now() - tGen) / 1000;

    // Deterministic shuffle
    const rngShuffle = mulberry32(55500 + ep * 71);
    for (let i = totalTrain - 1; i > 0; i--) {
      const j = Math.floor(rngShuffle() * (i + 1));
      const tmp = order[i];
      order[i] = order[j];
      order[j] = tmp;
    }

    let lossSum = 0;
    let correctSum = 0;
    for (let start = 0; start < totalTrain; start += batchSize) {
      const end = Math.min(totalTrain, start + batchSize);
      const bLen = end - start;
      zeroGradBuffers(grad);
      for (let b = start; b < end; b++) {
        const idx = order[b];
        const res = accumulateBackpropSingle(trainX, idx * 4096, trainY[idx], 1.0, w, sc, grad, false);
        lossSum += res.loss;
        if (res.correct) correctSum++;
      }
      opt.apply(w, grad, bLen, lr, 1e-4, false);
    }

    const vClean = evaluateCnn(w, valCleanX, valY, VAL_DIGITS);
    const vNarrow = evaluateCnn(w, valNarrowX, valY, VAL_DIGITS);
    const vSquashed = evaluateCnn(w, valSquashedX, valY, VAL_DIGITS);
    const vRot45 = evaluateCnn(w, valRot45X, valY, VAL_DIGITS);
    const vThick = evaluateCnn(w, valThickX, valY, VAL_DIGITS);
    const vBlindOod = evaluateCnn(w, valBlindScribbleX, valOodY, VAL_OOD);

    const composite =
      0.24 * vClean.accuracy +
      0.14 * vNarrow.accuracy +
      0.14 * vSquashed.accuracy +
      0.18 * vRot45.accuracy +
      0.12 * vThick.accuracy +
      0.18 * vBlindOod.accuracy;

    const trainLoss = lossSum / totalTrain;
    const trainAcc = correctSum / totalTrain;
    history.push({
      epoch: ep,
      trainLoss: Number(trainLoss.toFixed(4)),
      trainAcc: Number(trainAcc.toFixed(4)),
      valLoss: Number(vClean.loss.toFixed(4)),
      valAcc: Number(vClean.accuracy.toFixed(4)),
      valNarrowAcc: Number(vNarrow.accuracy.toFixed(4)),
      valSquashedAcc: Number(vSquashed.accuracy.toFixed(4)),
      valRot45Acc: Number(vRot45.accuracy.toFixed(4)),
      valThickAcc: Number(vThick.accuracy.toFixed(4)),
      valBlindOodAcc: Number(vBlindOod.accuracy.toFixed(4)),
    });

    if (composite > bestComposite) {
      bestComposite = composite;
      bestWeights = cloneCnnWeights(w, 'reference_cnn3');
      bestEpoch = ep;
      fs.writeFileSync(weightsPath, JSON.stringify(encodeCnnWeightsPayload(bestWeights)));
    }

    const epSec = (performance.now() - epStart) / 1000;
    console.log(
      `Ep ${ep} (${epSec.toFixed(1)}s, gen=${genSec.toFixed(1)}s) | tr=${(trainAcc * 100).toFixed(2)}% | ` +
        `clean=${(vClean.accuracy * 100).toFixed(2)}% narrow=${(vNarrow.accuracy * 100).toFixed(2)}% ` +
        `squash=${(vSquashed.accuracy * 100).toFixed(2)}% rot45=${(vRot45.accuracy * 100).toFixed(2)}% ` +
        `thick=${(vThick.accuracy * 100).toFixed(2)}% blindOOD=${(vBlindOod.accuracy * 100).toFixed(2)}% (comp=${(composite * 100).toFixed(2)}%)`
    );
  }

  const totalWallSec = priorTimeSec + (performance.now() - tStart) / 1000;
  fs.writeFileSync(
    resumePath,
    JSON.stringify({
      lastEpoch: endEpoch,
      elapsedSec: totalWallSec,
      bestComposite,
      bestEpoch,
      history,
      optStep: opt.step,
      optM: encodeGradBuffers(opt.m),
      optV: encodeGradBuffers(opt.v),
      currentWeights: encodeCnnWeightsPayload(w),
      bestWeights: encodeCnnWeightsPayload(bestWeights),
    })
  );

  // Quick held-out test check (skip on intermediate single-epoch runs when --skip-test is passed)
  const skipTest = args.includes('--skip-test');
  let testCleanEval: { accuracy: number; loss: number; correct: number } | null = null;
  if (!skipTest) {
    const testCleanX = new Float32Array(10000 * 4096);
    for (let i = 0; i < 10000; i++) upsample28To64(testClean28, i * 784, testCleanX, i * 4096);
    testCleanEval = evaluateCnn(bestWeights, testCleanX, testCleanY, 10000);
    console.log(
      `Best ep=${bestEpoch} | test_clean (n=10,000) = ${(testCleanEval.accuracy * 100).toFixed(2)}% (${testCleanEval.correct}/10000) | cumTime=${totalWallSec.toFixed(1)}s`
    );
  } else {
    console.log(`Best ep=${bestEpoch} (comp=${(bestComposite * 100).toFixed(2)}%) | cumTime=${totalWallSec.toFixed(1)}s`);
  }

  const payload = encodeCnnWeightsPayload(bestWeights);
  fs.writeFileSync(weightsPath, JSON.stringify(payload));
  const rawBytes = fs.readFileSync(weightsPath);
  const sha256 = crypto.createHash('sha256').update(rawBytes).digest('hex');

  fs.writeFileSync(
    path.join(root, 'train_v3', 'checkpoint_v3_reference.json'),
    JSON.stringify(
      {
        modelId: 'cnn-64-11-ref3',
        architecture: '16->32->48->96->11',
        parameters: payload.architecture.parameterCount,
        seed: 42,
        bestEpoch,
        epochsExecuted: endEpoch,
        wallTimeSeconds: Number(totalWallSec.toFixed(2)),
        weightsSha256: sha256,
        weightsSizeBytes: rawBytes.length,
        testCleanAccuracy: testCleanEval?.accuracy ?? null,
        testCleanCorrect: testCleanEval?.correct ?? null,
        testCleanLoss: testCleanEval?.loss ?? null,
        history,
      },
      null,
      2
    )
  );
  console.log('Saved public/weights/v3_reference_cnn.json & train_v3/checkpoint_v3_reference.json');
}

main();
