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
import { generateOodSample64, mulberry32 } from '../experiment_v2/distortions64.ts';
import {
  accumulateBackpropSingle,
  CnnAdamOptimizer,
  CnnGradBuffers,
  createCnnGradBuffers,
  createCnnTrainScratch,
  initCnnWeights,
  zeroGradBuffers,
} from './cnn64_trainer.ts';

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

export function evaluateCnn(
  w: DecodedCnnWeights,
  x64: Float32Array,
  y: Uint8Array,
  count: number
): { accuracy: number; loss: number; correct: number } {
  const sc = createForwardScratch();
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
  const rawDir = path.join(root, 'data', 'raw');

  console.log(`Loading MNIST raw IDX archives (epochs ${startEpoch}..${endEpoch})...`);
  const trainAll28 = readIdxImages(path.join(rawDir, 'train-images-idx3-ubyte.gz'));
  const trainAllY = readIdxLabels(path.join(rawDir, 'train-labels-idx1-ubyte.gz'));
  const testClean28 = readIdxImages(path.join(rawDir, 't10k-images-idx3-ubyte.gz'));
  const testCleanY = readIdxLabels(path.join(rawDir, 't10k-labels-idx1-ubyte.gz'));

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
  const TRAIN_OOD = 3000;
  const VAL_DIGITS = 5000;
  const VAL_OOD = 300;

  const trainX = new Float32Array((TRAIN_DIGITS + TRAIN_OOD) * 4096);
  const trainY = new Uint8Array(TRAIN_DIGITS + TRAIN_OOD);
  for (let i = 0; i < TRAIN_DIGITS; i++) {
    const src = perm[i];
    upsample28To64(trainAll28, src * 784, trainX, i * 4096);
    trainY[i] = trainAllY[src];
  }
  const rngOodTrain = mulberry32(202601);
  for (let i = 0; i < TRAIN_OOD; i++) {
    generateOodSample64('noise', rngOodTrain, trainX, (TRAIN_DIGITS + i) * 4096);
    trainY[TRAIN_DIGITS + i] = CNN_OOD_CLASS;
  }

  const valX = new Float32Array((VAL_DIGITS + VAL_OOD) * 4096);
  const valY = new Uint8Array(VAL_DIGITS + VAL_OOD);
  for (let i = 0; i < VAL_DIGITS; i++) {
    const src = perm[TRAIN_DIGITS + i];
    upsample28To64(trainAll28, src * 784, valX, i * 4096);
    valY[i] = trainAllY[src];
  }
  const rngOodVal = mulberry32(202602);
  for (let i = 0; i < VAL_OOD; i++) {
    generateOodSample64('noise', rngOodVal, valX, (VAL_DIGITS + i) * 4096);
    valY[VAL_DIGITS + i] = CNN_OOD_CLASS;
  }

  const testX = new Float32Array(10000 * 4096);
  for (let i = 0; i < 10000; i++) upsample28To64(testClean28, i * 784, testX, i * 4096);

  console.log(`Upsampling complete in ${((performance.now() - tStart) / 1000).toFixed(1)}s. Training cnn-64-11...`);

  let w = initCnnWeights(42, 64, CNN_NUM_CLASSES);
  const sc = createCnnTrainScratch(64, CNN_NUM_CLASSES);
  const grad = createCnnGradBuffers(64, CNN_NUM_CLASSES);
  const opt = new CnnAdamOptimizer(64, CNN_NUM_CLASSES);

  const totalTrain = TRAIN_DIGITS + TRAIN_OOD;
  const order = new Int32Array(totalTrain);
  for (let i = 0; i < totalTrain; i++) order[i] = i;

  const batchSize = 64;
  let history: Array<{ epoch: number; trainLoss: number; trainAcc: number; valLoss: number; valAcc: number }> = [];
  let bestValAcc = -1;
  let bestWeights = cloneCnnWeights(w);
  let bestEpoch = 0;
  let priorTimeSec = 0;

  const resumePath = path.join(root, 'train_v2', 'resume_v2_state.json');
  const weightsPath = path.join(root, 'public', 'weights', 'v2_baseline_cnn.json');

  if (startEpoch > 1 && fs.existsSync(resumePath)) {
    const res = JSON.parse(fs.readFileSync(resumePath, 'utf-8'));
    w = decodeCnnWeightsPayload(res.currentWeights as CnnWeightsPayload);
    bestWeights = decodeCnnWeightsPayload(res.bestWeights as CnnWeightsPayload);
    bestValAcc = res.bestValAcc;
    bestEpoch = res.bestEpoch;
    history = res.history;
    priorTimeSec = res.elapsedSec;
    opt.step = res.optStep;
    restoreGradBuffers(opt.m, res.optM);
    restoreGradBuffers(opt.v, res.optV);
    console.log(`Resumed from epoch ${startEpoch - 1} (bestVal=${(bestValAcc * 100).toFixed(2)}% @ ep ${bestEpoch}).`);
  }

  for (let ep = startEpoch; ep <= endEpoch; ep++) {
    const epStart = performance.now();
    const lr = ep === 1 ? 0.0022 : ep === 2 ? 0.0015 : ep === 3 ? 0.0009 : 0.0004;

    const rngShuffle = mulberry32(777 + ep * 31);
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

    const valDigitsEval = evaluateCnn(w, valX, valY, VAL_DIGITS);
    const valAllEval = evaluateCnn(w, valX, valY, VAL_DIGITS + VAL_OOD);
    const trainLoss = lossSum / totalTrain;
    const trainAcc = correctSum / totalTrain;

    history.push({
      epoch: ep,
      trainLoss: Number(trainLoss.toFixed(4)),
      trainAcc: Number(trainAcc.toFixed(4)),
      valLoss: Number(valAllEval.loss.toFixed(4)),
      valAcc: Number(valDigitsEval.accuracy.toFixed(4)),
    });

    if (valAllEval.accuracy > bestValAcc) {
      bestValAcc = valAllEval.accuracy;
      bestWeights = cloneCnnWeights(w, 'baseline_cnn');
      bestEpoch = ep;
      fs.writeFileSync(weightsPath, JSON.stringify(encodeCnnWeightsPayload(bestWeights)));
    }

    console.log(
      `Epoch ${ep} (${((performance.now() - epStart) / 1000).toFixed(1)}s) | ` +
        `train=${(trainAcc * 100).toFixed(2)}% | val_digits=${(valDigitsEval.accuracy * 100).toFixed(2)}% | val_all=${(valAllEval.accuracy * 100).toFixed(2)}%`
    );
  }

  const totalWallSec = priorTimeSec + (performance.now() - tStart) / 1000;

  // Save resume snapshot
  fs.writeFileSync(
    resumePath,
    JSON.stringify({
      lastEpoch: endEpoch,
      elapsedSec: totalWallSec,
      bestValAcc,
      bestEpoch,
      history,
      optStep: opt.step,
      optM: encodeGradBuffers(opt.m),
      optV: encodeGradBuffers(opt.v),
      currentWeights: encodeCnnWeightsPayload(w),
      bestWeights: encodeCnnWeightsPayload(bestWeights),
    })
  );

  const testEval = evaluateCnn(bestWeights, testX, testCleanY, 10000);
  console.log(
    `Best epoch=${bestEpoch} | MNIST test_clean (n=10,000) = ${(testEval.accuracy * 100).toFixed(2)}% (${testEval.correct}/10000) | cumulative time=${totalWallSec.toFixed(1)}s`
  );

  const payload = encodeCnnWeightsPayload(bestWeights);
  fs.writeFileSync(weightsPath, JSON.stringify(payload));
  const rawBytes = fs.readFileSync(weightsPath);
  const sha256 = crypto.createHash('sha256').update(rawBytes).digest('hex');

  fs.writeFileSync(
    path.join(root, 'train_v2', 'checkpoint_v2_baseline.json'),
    JSON.stringify(
      {
        modelId: 'cnn-64-11',
        seed: 42,
        bestEpoch,
        epochsExecuted: endEpoch,
        wallTimeSeconds: Number(totalWallSec.toFixed(2)),
        weightsSha256: sha256,
        weightsSizeBytes: rawBytes.length,
        testCleanAccuracy: testEval.accuracy,
        testCleanCorrect: testEval.correct,
        testCleanLoss: testEval.loss,
        history,
      },
      null,
      2
    )
  );
  console.log('Saved public/weights/v2_baseline_cnn.json & train_v2/checkpoint_v2_baseline.json');
}

main();
