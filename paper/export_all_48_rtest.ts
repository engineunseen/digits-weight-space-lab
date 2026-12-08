/** Export all 48 held-out R_test samples with exact predictions across key slots including Slot 8 (CWSR-QP). */
import fs from 'node:fs';
import path from 'node:path';
import { CNN_OOD_CLASS, decodeCnnWeightsPayload, runCnnInference } from '../src/lib/cnn64.ts';
import type { CnnWeightsPayload } from '../src/lib/cnn64.ts';

const ROOT = path.resolve(import.meta.dirname, '..');
const rawR = JSON.parse(fs.readFileSync(path.join(ROOT, 'data/repair_set_R.json'), 'utf-8'));

// Exact same chronological split as run_slot5_cwsr_eval.ts
const chron = [...rawR.samples].sort((a: any, b: any) => a.createdAt.localeCompare(b.createdAt));
let blkIdx = 1;
const seen = new Set<number>();
const cnt: Record<string, number> = {};
const rTest: Array<{ idx: number; slotId: string; block: string; trueLabel: number; x64: Float32Array }> = [];

for (let i = 0; i < chron.length; i++) {
  const s = chron[i];
  const prev = i > 0 ? chron[i - 1] : null;
  if (prev && prev.trueLabel === 9 && seen.size >= 9 && (s.trueLabel === CNN_OOD_CLASS || s.trueLabel === 0)) {
    blkIdx++;
    seen.clear();
  }
  const block = blkIdx === 1 ? 'b1' : blkIdx === 2 ? 'b2' : blkIdx === 3 ? 'b3' : blkIdx === 4 ? 'b4' : 'manual';
  if (s.trueLabel <= 9) seen.add(s.trueLabel);
  const key = `${block}-${s.trueLabel}`;
  cnt[key] = (cnt[key] ?? 0) + 1;
  const occ = cnt[key];
  const slotId = `${block}-${s.trueLabel === 10 ? 'ood' : s.trueLabel}-${occ}`;
  const isTrain =
    block !== 'manual' &&
    ((s.trueLabel === CNN_OOD_CLASS && blkIdx <= 2 && occ === 1) || (s.trueLabel !== CNN_OOD_CLASS && occ <= 2));
  if (!isTrain) {
    rTest.push({
      idx: rTest.length + 1,
      slotId,
      block,
      trueLabel: s.trueLabel,
      x64: Float32Array.from(s.input64x64),
    });
  }
}

const modelFiles: Array<[string, string]> = [
  ['base', 'public/weights/v3_reference_cnn.json'],
  ['h2', 'public/weights/v3_r_llm_direct.json'],
  ['int1', 'public/weights/v3_r_llm_interactive.json'],
  ['int4', 'public/weights/v3_r_llm_interactive_plus.json'],
  ['cwsr', 'public/weights/v3_r_cwsr.json'],
  ['grow', 'public/weights/v3_r_growth.json'],
  ['sgd', 'public/weights/v3_r_sgd.json'],
  ['qp8', 'experiment_v3/v3_r_cwsr_qp_md.json'],
];

const decoded = modelFiles.map(([k, rel]) => [
  k,
  decodeCnnWeightsPayload(JSON.parse(fs.readFileSync(path.join(ROOT, rel), 'utf-8')) as CnnWeightsPayload),
] as const);

const out = rTest.map((sp) => {
  const preds: Record<string, number> = {};
  for (const [k, w] of decoded) preds[k] = runCnnInference(sp.x64, w).top1;
  const hex64 = Array.from(sp.x64, (v) => Math.max(0, Math.min(15, Math.round(v * 15))).toString(16)).join('');
  return { idx: sp.idx, slotId: sp.slotId, block: sp.block, trueLabel: sp.trueLabel, preds, hex64 };
});

const outPath = path.join(ROOT, 'paper/all_48_rtest.json');
fs.writeFileSync(outPath, JSON.stringify(out));
console.log(`Exported ${out.length} R_test samples with all 7 key models (incl. Slot 8 QP8) to ${outPath}`);
