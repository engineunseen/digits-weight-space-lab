import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import {
  CNN_OOD_CLASS,
  createForwardScratch,
  CnnWeightsPayload,
  decodeCnnWeightsPayload,
  forwardCnnBackbone,
  runCnnInference,
} from '../src/lib/cnn64.ts';
import { preprocessGrayscaleTo64x64, upsample28To64 } from '../src/lib/preprocess64.ts';
import { generateAugmentedDigit64, generateOodSample64, mulberry32 } from '../experiment_v2/distortions64.ts';

function readIdxImages(gzPath: string): Float32Array {
  const buf = zlib.gunzipSync(fs.readFileSync(gzPath));
  const count = buf.readUInt32BE(4);
  const rows = buf.readUInt32BE(8);
  const cols = buf.readUInt32BE(12);
  const data = new Float32Array(count * rows * cols);
  for (let i = 0; i < data.length; i++) data[i] = buf[16 + i] / 255.0;
  return data;
}
function readIdxLabels(gzPath: string): Uint8Array {
  const buf = zlib.gunzipSync(fs.readFileSync(gzPath));
  const count = buf.readUInt32BE(4);
  return new Uint8Array(buf.subarray(8, 8 + count));
}

function splitRTrain(raw: any) {
  const chron = [...raw.samples].sort((a: any, b: any) => a.createdAt.localeCompare(b.createdAt));
  let blkIdx = 1;
  let seen = new Set<number>();
  const cnt: Record<string, number> = {};
  const rTrain: any[] = [];
  for (let i = 0; i < chron.length; i++) {
    const s = chron[i];
    const prev = i > 0 ? chron[i - 1] : null;
    if (prev && prev.trueLabel === 9 && seen.size >= 9 && (s.trueLabel === CNN_OOD_CLASS || s.trueLabel === 0)) {
      blkIdx++; seen = new Set<number>();
    }
    const blk = blkIdx === 1 ? 'b1' : blkIdx === 2 ? 'b2' : blkIdx === 3 ? 'b3' : blkIdx === 4 ? 'b4' : 'manual';
    if (s.trueLabel <= 9) seen.add(s.trueLabel);
    const key = `${blk}-${s.trueLabel}`;
    cnt[key] = (cnt[key] ?? 0) + 1;
    const occ = cnt[key];
    const slotId = `${blk}-${s.trueLabel === 10 ? 'ood' : s.trueLabel}-${occ}`;
    if (blk !== 'manual' && ((s.trueLabel === 10 && blkIdx <= 2 && occ === 1) || (s.trueLabel !== 10 && occ <= 2))) {
      rTrain.push({ slotId, block: blk, variant: occ, trueLabel: s.trueLabel, x64: Float32Array.from(s.input64x64) });
    }
  }
  return rTrain;
}

function makeSyntheticCanvas(drawFn: (buf: Float32Array, W: number) => void): Float32Array {
  const W = 280;
  const buf = new Float32Array(W * W);
  drawFn(buf, W);
  return preprocessGrayscaleTo64x64(buf, W, W, { skipPolarityCheck: true }).input64x64;
}

function drawSeg(buf: Float32Array, W: number, x0: number, y0: number, x1: number, y1: number, r: number, val: number, dashed = false, dashLen = 14, gapLen = 12) {
  const dx = x1 - x0;
  const dy = y1 - y0;
  const len = Math.hypot(dx, dy);
  const steps = Math.max(1, Math.ceil(len * 2));
  const period = dashLen + gapLen;
  for (let s = 0; s <= steps; s++) {
    const t = s / steps;
    const d = t * len;
    if (dashed && (d % period) > dashLen) continue;
    const cx = x0 + dx * t;
    const cy = y0 + dy * t;
    const minX = Math.max(0, Math.floor(cx - r));
    const maxX = Math.min(W - 1, Math.ceil(cx + r));
    const minY = Math.max(0, Math.floor(cy - r));
    const maxY = Math.min(W - 1, Math.ceil(cy + r));
    for (let y = minY; y <= maxY; y++) {
      for (let x = minX; x <= maxX; x++) {
        if ((x - cx) ** 2 + (y - cy) ** 2 <= r * r) {
          buf[y * W + x] = Math.max(buf[y * W + x], val);
        }
      }
    }
  }
}

function drawPostalBg(buf: Float32Array, W: number, val = 1.0) {
  const xL = 75, xR = 205, yT = 30, yM = 140, yB = 250, r = 3.2;
  drawSeg(buf, W, xL, yT, xR, yT, r, val, true, 16, 12);
  drawSeg(buf, W, xL, yM, xR, yM, r, val, true, 16, 12);
  drawSeg(buf, W, xL, yB, xR, yB, r, val, true, 16, 12);
  drawSeg(buf, W, xL, yT, xL, yB, r, val, true, 16, 12);
  drawSeg(buf, W, xR, yT, xR, yB, r, val, true, 16, 12);
  drawSeg(buf, W, xR, yT, xL, yM, r, val, true, 14, 14);
  drawSeg(buf, W, xR, yM, xL, yB, r, val, true, 14, 14);
}

function evalFast(headW: Float32Array, headb: Float32Array, H: Float32Array, Y: Uint8Array, n: number) {
  let ok = 0;
  for (let i = 0; i < n; i++) {
    const off = i * 96;
    let bestK = 0, bestL = -Infinity;
    for (let k = 0; k < 11; k++) {
      let s = headb[k];
      const row = k * 96;
      for (let j = 0; j < 96; j++) s += H[off + j] * headW[row + j];
      if (s > bestL) { bestL = s; bestK = k; }
    }
    if (bestK === Y[i]) ok++;
  }
  return ok;
}

export const INTERACTIVE_ROUND1_EDITS: Array<{ k: number; j: number; dw: number; desc: string }> = [
  // 1. Disarm Class 8 false attractor on dashed grids (targeted, without breaking clean MNIST 8)
  { k: 8, j: 61, dw: -0.14, desc: 'Dampen dashed-grid neuron j61 on Class 8 (0/P->8)' },
  { k: 8, j: 60, dw: -0.10, desc: 'Dampen dashed-corner neuron j60 on Class 8' },
  { k: 8, j: 17, dw: -0.16, desc: 'Gate Class 8 off diagonal bars j17' },

  // 2. Recover Blind OOD safety (Slot 2 88.8% -> 52.9%) via pure OOD detectors + Letter P OOD separation
  { k: 10, j: 65, dw: -0.05, desc: 'Ease w10[65] (0.53->0.48) to save R_train digits while keeping Blind OOD ~83%+' },
  { k: 10, j: 35, dw: +0.18, desc: 'Boost pure OOD-selective neuron j35' },
  { k: 10, j: 41, dw: +0.14, desc: 'Boost pure OOD-selective neuron j41' },
  { k: 10, j: 13, dw: +0.12, desc: 'Boost OOD-selective neuron j13 (fixes Letter P dashed -> OOD)' },
  { k: 10, j: 48, dw: +0.12, desc: 'Restore OOD sensitivity on j48 (fixes scribbles & Letter P -> OOD)' },
  { k: 10, j: 46, dw: -0.10, desc: 'Inhibit OOD when true structured digit neuron j46 activates' },

  // 3. Rescue Thick 0 on dashed frame (User Case 2: 0 -> 8) & postal 0 while preserving clean MNIST
  { k: 0, j: 65, dw: +0.42, desc: 'Neutralize negative w0[65] penalty (-0.37->+0.05) crushing thick 0 in dashed box' },
  { k: 0, j: 60, dw: +0.18, desc: 'Ease negative w0[60] (-0.33->-0.15) where thick 0 fired Class 8' },
  { k: 0, j: 16, dw: +0.14, desc: 'Lift negative w0[16] (-0.10->+0.04) to close 0 vs 8 margin on dashed box' },
  { k: 0, j: 86, dw: +0.14, desc: 'Neutralize negative w0[86] (-0.20->-0.06) for thick dashed 0' },
  { k: 0, j: 39, dw: +0.22, desc: 'Neutralize negative w0[39] (-0.17->+0.05) so thick 0 beats Class 8 clearly' },
  { k: 0, j: 29, dw: +0.20, desc: 'Boost postal-0 detector j29' },
  { k: 0, j: 84, dw: +0.12, desc: 'Boost loop-0 detector j84' },

  // 4. Rescue Class 1 (was 0/8 in Slot 2)
  { k: 1, j: 14, dw: +0.28, desc: 'Boost Class-1 detector j14' },
  { k: 1, j: 17, dw: +0.22, desc: 'Activate slanted postal-1 neuron j17' },

  // 5. Fix thin postal 3 bare (User Case 5: 3 -> 7) without stealing 7 or hurting MNIST
  { k: 3, j: 86, dw: +0.18, desc: 'Boost postal-3 core neuron j86' },
  { k: 3, j: 93, dw: +0.34, desc: 'Flip negative w3[93] (-0.22->+0.12) so thin slanted 3 beats 7' },
  { k: 3, j: 49, dw: +0.16, desc: 'Boost thin-3 secondary curve neuron j49' },
  { k: 7, j: 86, dw: -0.06, desc: 'Mildly reduce j86 leak into Class 7 on thin 3' },

  // 6. Postal 7 calibration without breaking User5 thin 3
  { k: 7, j: 93, dw: +0.08, desc: 'Boost Class-7 detector j93' },
  { k: 7, j: 37, dw: +0.16, desc: 'Lift Class-7 j37 (-0.15->+0.01)' },

  // 7. Rescue Class 6 (was 0/8 in Slot 2)
  { k: 6, j: 78, dw: +0.28, desc: 'Boost Class-6 detector j78' },
  { k: 6, j: 30, dw: +0.24, desc: 'Boost Class-6 detector j30' },
  { k: 6, j: 8,  dw: +0.16, desc: 'Boost Class-6 neuron j8' },

  // 8. Rescue Class 5 & Class 9 in R_train
  { k: 5, j: 24, dw: +0.18, desc: 'Boost postal-5 neuron j24' },
  { k: 5, j: 45, dw: +0.14, desc: 'Boost lower-curve-5 neuron j45' },
  { k: 9, j: 24, dw: +0.18, desc: 'Boost postal-9 neuron j24' },
];

function main() {
  const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
  const baseW = decodeCnnWeightsPayload(JSON.parse(fs.readFileSync(path.join(root, 'public/weights/v3_reference_cnn.json'), 'utf-8')) as CnnWeightsPayload);
  const s2W = decodeCnnWeightsPayload(JSON.parse(fs.readFileSync(path.join(root, 'public/weights/v3_r_llm_direct.json'), 'utf-8')) as CnnWeightsPayload);
  const rawR = JSON.parse(fs.readFileSync(path.join(root, 'data/repair_set_R.json'), 'utf-8'));
  const rTrain = splitRTrain(rawR);

  const sc = createForwardScratch(baseW.c1Channels, baseW.c2Channels, baseW.c3Channels);
  const rTrainH = new Float32Array(rTrain.length * 96);
  const rTrainY = new Uint8Array(rTrain.length);
  const tmp = new Float32Array(96);
  for (let i = 0; i < rTrain.length; i++) {
    forwardCnnBackbone(rTrain[i].x64, 0, baseW, sc, tmp);
    rTrainH.set(tmp, i * 96);
    rTrainY[i] = rTrain[i].trueLabel;
  }

  const rawDir = path.join(root, 'data/raw');
  const trainAll28 = readIdxImages(path.join(rawDir, 'train-images-idx3-ubyte.gz'));
  const trainAllY = readIdxLabels(path.join(rawDir, 'train-labels-idx1-ubyte.gz'));
  const rngSplit = mulberry32(42);
  const perm = new Int32Array(60000);
  for (let i = 0; i < 60000; i++) perm[i] = i;
  for (let i = 59999; i > 0; i--) {
    const j = Math.floor(rngSplit() * (i + 1));
    const t = perm[i]; perm[i] = perm[j]; perm[j] = t;
  }
  const train55k = perm.slice(0, 55000);
  const val5k = perm.slice(55000, 60000);

  const valX = new Float32Array(5000 * 4096);
  const valY = new Uint8Array(5000);
  for (let i = 0; i < 5000; i++) {
    upsample28To64(trainAll28, val5k[i] * 784, valX, i * 4096);
    valY[i] = trainAllY[val5k[i]];
  }
  const valH = new Float32Array(5000 * 96);
  for (let i = 0; i < 5000; i++) {
    forwardCnnBackbone(valX, i * 4096, baseW, sc, tmp);
    valH.set(tmp, i * 96);
  }

  const rngReplay = mulberry32(0);
  const rOrder = new Int32Array(55000);
  for (let i = 0; i < 55000; i++) rOrder[i] = i;
  for (let i = 54999; i > 0; i--) {
    const j = Math.floor(rngReplay() * (i + 1));
    const t = rOrder[i]; rOrder[i] = rOrder[j]; rOrder[j] = t;
  }
  const repX = new Float32Array(1850 * 4096);
  const repY = new Uint8Array(1850);
  const sA = new Float32Array(4096), sB = new Float32Array(4096);
  for (let i = 0; i < 1500; i++) {
    const idx = train55k[rOrder[i]];
    if (i < 600) upsample28To64(trainAll28, idx * 784, repX, i * 4096);
    else generateAugmentedDigit64(trainAll28, idx, trainAllY[idx], rngReplay, repX, i * 4096, sA, sB);
    repY[i] = trainAllY[idx];
  }
  const rngOod = mulberry32(8881);
  for (let i = 0; i < 350; i++) {
    generateOodSample64(i < 280 ? 'scribble' : 'noise', rngOod, repX, (1500 + i) * 4096);
    repY[1500 + i] = CNN_OOD_CLASS;
  }
  const repH = new Float32Array(1850 * 96);
  for (let i = 0; i < 1850; i++) {
    forwardCnnBackbone(repX, i * 4096, baseW, sc, tmp);
    repH.set(tmp, i * 96);
  }

  const w = new Float32Array(s2W.headW);
  for (const e of INTERACTIVE_ROUND1_EDITS) w[e.k * 96 + e.j] += e.dw;

  const rt = evalFast(w, s2W.headb, rTrainH, rTrainY, rTrain.length);
  const vl = evalFast(w, s2W.headb, valH, valY, 5000);
  const rd = evalFast(w, s2W.headb, repH.subarray(0, 1500 * 96), repY.subarray(0, 1500), 1500);
  const ro = evalFast(w, s2W.headb, repH.subarray(1500 * 96), repY.subarray(1500), 350);

  let diffS2 = 0, diffBase = 0;
  for (let i = 0; i < w.length; i++) {
    if (Math.abs(w[i] - s2W.headW[i]) > 1e-6) diffS2++;
    if (Math.abs(w[i] - baseW.headW[i]) > 1e-6) diffBase++;
  }

  console.log(`ROUND 1 FINAL CANDIDATE (${INTERACTIVE_ROUND1_EDITS.length} edits atop Slot 2, diffVsSlot2=${diffS2}, diffVsBase=${diffBase}):`);
  console.log(`  R_train:     Slot2=36/82 (43.9%) -> Slot3=${rt}/82 (${(rt/82*100).toFixed(1)}%)`);
  console.log(`  MNIST val5k: Slot2=97.62% -> Slot3=${(vl/5000*100).toFixed(2)}%`);
  console.log(`  Replay Dig:  Slot2=96.13% -> Slot3=${(rd/1500*100).toFixed(2)}%`);
  console.log(`  Replay OOD:  Slot2=74.0%  -> Slot3=${(ro/350*100).toFixed(1)}%`);

  const cases = [
    { name: 'User1 Thin 5 dashed', expected: 5, x: makeSyntheticCanvas((b, W) => { drawPostalBg(b, W, 1.0); const r = 4.0; drawSeg(b, W, 75, 30, 205, 30, r, 1.0); drawSeg(b, W, 75, 30, 75, 140, r, 1.0); drawSeg(b, W, 75, 140, 205, 140, r, 1.0); drawSeg(b, W, 205, 140, 205, 250, r, 1.0); drawSeg(b, W, 75, 250, 205, 250, r, 1.0); }) },
    { name: 'User2 Thick 0 dashed', expected: 0, x: makeSyntheticCanvas((b, W) => { drawPostalBg(b, W, 1.0); const r = 9.0; drawSeg(b, W, 75, 30, 205, 30, r, 1.0); drawSeg(b, W, 205, 30, 205, 250, r, 1.0); drawSeg(b, W, 75, 250, 205, 250, r, 1.0); drawSeg(b, W, 75, 30, 75, 250, r, 1.0); }) },
    { name: 'User3 Letter P dashed', expected: 10, x: makeSyntheticCanvas((b, W) => { drawPostalBg(b, W, 1.0); const r = 9.0; drawSeg(b, W, 75, 30, 205, 30, r, 1.0); drawSeg(b, W, 205, 30, 205, 140, r, 1.0); drawSeg(b, W, 75, 140, 205, 140, r, 1.0); drawSeg(b, W, 75, 30, 75, 250, r, 1.0); }) },
    { name: 'User4 Single diag dashed', expected: 10, x: makeSyntheticCanvas((b, W) => { drawPostalBg(b, W, 1.0); drawSeg(b, W, 205, 30, 75, 140, 7.0, 1.0); }) },
    { name: 'User5 Thin postal 3 bare', expected: 3, x: makeSyntheticCanvas((b, W) => { const r = 2.8; drawSeg(b, W, 85, 35, 195, 35, r, 1.0); drawSeg(b, W, 195, 35, 95, 138, r, 1.0); drawSeg(b, W, 95, 138, 195, 138, r, 1.0); drawSeg(b, W, 195, 138, 90, 245, r, 1.0); }) },
    { name: 'User6 Postal 7 dashed', expected: 7, x: makeSyntheticCanvas((b, W) => { drawPostalBg(b, W, 1.0); const r = 7.0; drawSeg(b, W, 75, 30, 205, 30, r, 1.0); drawSeg(b, W, 205, 30, 75, 140, r, 1.0); drawSeg(b, W, 75, 140, 75, 250, r, 1.0); }) },
  ];

  console.log('\nSynthetic User Cases (Slot 2 -> Slot 3 Round 1):');
  for (const c of cases) {
    const r2 = runCnnInference(c.x, s2W);
    const r3 = runCnnInference(c.x, { ...s2W, headW: w });
    console.log(
      `  ${c.name.padEnd(26)} | Slot2: ${r2.top1}(${(r2.confidence*100).toFixed(0)}%) -> Slot3: ${r3.top1}(${(r3.confidence*100).toFixed(0)}%, L=${r3.logits[r3.top1].toFixed(2)}) | Exp ${c.expected}=${(r3.probabilities[c.expected]*100).toFixed(1)}% (L=${r3.logits[c.expected].toFixed(2)})`
    );
  }

  for (const [idx, cA, cB] of [[1, 0, 8], [4, 3, 7]] as const) {
    const res = runCnnInference(cases[idx].x, { ...s2W, headW: w });
    const contribs = Array.from({ length: 96 }, (_, j) => ({
      j,
      h: res.hiddenActivations[j],
      dDiff: res.hiddenActivations[j] * (w[cA * 96 + j] - w[cB * 96 + j]),
      wA: w[cA * 96 + j],
      wB: w[cB * 96 + j],
    })).filter(x => x.h > 3.5).sort((a, b) => a.dDiff - b.dDiff);
    console.log(`\nTop-5 bottlenecks for ${cases[idx].name} (${cA} vs ${cB}):`);
    for (const x of contribs.slice(0, 6)) {
      console.log(`  j=${x.j}: h=${x.h.toFixed(1)} w${cA}=${x.wA.toFixed(2)} w${cB}=${x.wB.toFixed(2)} diffContrib=${x.dDiff.toFixed(2)}`);
    }
  }
}

main();
