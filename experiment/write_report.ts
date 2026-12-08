import fs from 'node:fs';
import path from 'node:path';

function pct(v: number, digits = 2): string {
  return `${(v * 100).toFixed(digits)}%`;
}

function ci(arr: [number, number]): string {
  return `[${(arr[0] * 100).toFixed(2)}%, ${(arr[1] * 100).toFixed(2)}%]`;
}

function pval(p?: number): string {
  if (p === undefined) return '—';
  if (p < 1e-4) return '<0.0001';
  return p.toFixed(4);
}

function main() {
  const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
  const results: any = JSON.parse(
    fs.readFileSync(path.join(root, 'results.json'), 'utf-8')
  );

  const lines: string[] = [];
  lines.push('# Отчёт по эксперименту: точечный ремонт весов vs дообучение (независимая реплика)');
  lines.push('');
  lines.push(`- **Эталонная сеть (пациент A0)**: \`${results.patientModel.id}\`, \`${results.patientModel.parameters}\` параметров`);
  lines.push(`- **Точность эталонной A0 на test_clean (n=10 000)**: **${pct(results.patientModel.testCleanAccuracy)}**, 95% ДИ Вильсона ${ci(results.patientModel.testCleanWilson95)}`);
  lines.push(`- **Среда и время полного прогона**: \`${results.runtime.nodeVersion}\`, \`${results.runtime.totalWallTimeSeconds} s\`, пик RSS \`${(results.runtime.peakRssBytes / (1024 * 1024)).toFixed(1)} MB\``);
  lines.push(`- **Подбор гиперпараметров (строго по val)**: \`A1 lr = ${results.valTuning.selectedA1Lr}\`, \`A2 lr = ${results.valTuning.selectedA2Lr}\``);
  lines.push('');

  lines.push('## 1. Кривые поломки эталонной сети A0');
  lines.push('');
  lines.push('| Семейство | Точность (n=10 000) | 95% ДИ Вильсона | Средняя уверенность на ошибках |');
  lines.push('|---|---:|---:|---:|');
  for (const [fam, rep] of Object.entries<any>(results.breakageCurves)) {
    lines.push(`| ${fam} | ${pct(rep.accuracy)} | ${ci(rep.wilson95)} | ${pct(rep.errorMeanConfidence, 1)} |`);
  }
  lines.push('');

  lines.push('## 2. Ремонт: A1 (только W2, b2) vs A2 (все веса) vs A3 (случайный контроль)');
  lines.push('');
  lines.push('Среднее по 5 сидам (`s0..s4`, +1000 примеров `replay`). Сдвиги (`+fixed / -broken`) и McNemar `p` приведены для сида 0 относительно эталонной сети `A0`.');
  lines.push('');
  lines.push('| Семейство | n (R) | A1 сем. | A1 clean | A1 сдвиги (+ / -) | A2 сем. | A2 clean | A2 сдвиги (+ / -) | A3 сем. | A3 clean |');
  lines.push('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|');
  for (const fam of ['narrow', 'wide', 'rot45', 'rot90', 'shear', 'thick']) {
    for (const n of ['10', '30', '100', '1000']) {
      const cell = results.repairGrid[fam][n];
      const a1 = cell.A1;
      const a2 = cell.A2;
      const a3 = cell.A3;
      lines.push(
        `| ${fam} | ${n} | ${pct(a1.meanFamilyAcc)} | ${pct(a1.meanCleanAcc)} | +${a1.seed0.family.flipsFixed}/-${a1.seed0.clean.flipsBroken} (p=${pval(a1.seed0.family.mcnemarP)}) | ${pct(a2.meanFamilyAcc)} | ${pct(a2.meanCleanAcc)} | +${a2.seed0.family.flipsFixed}/-${a2.seed0.clean.flipsBroken} (p=${pval(a2.seed0.family.mcnemarP)}) | ${pct(a3.meanFamilyAcc)} | ${pct(a3.meanCleanAcc)} |`
      );
    }
  }
  lines.push('');

  lines.push('## 3. Ограниченный ремонт весов A5 (narrow и thick, бюджеты k = 10, 50, 200)');
  lines.push('');
  lines.push('| Семейство | Бюджет k | Метод | Точность на семействе | Точность на clean | Сдвиги (+ / -) | Время (с) |');
  lines.push('|---|---:|---|---:|---:|---:|---:|');
  for (const fam of ['narrow', 'thick']) {
    for (const k of ['10', '50', '200']) {
      for (const m of ['A5a', 'A5b'] as const) {
        const row = results.a5Sparse[fam][k][m];
        lines.push(
          `| ${fam} | ${k} | ${m === 'A5a' ? 'A5a (аналитический, 1 шаг)' : 'A5b (градиентный top-k)'} | ${pct(row.meanFamilyAcc)} | ${pct(row.meanCleanAcc)} | +${row.run0.family.flipsFixed}/-${row.run0.clean.flipsBroken} | ${row.meanTimeSec.toFixed(3)} |`
        );
      }
    }
  }
  lines.push('');

  lines.push('## 4. Расширение скрытого слоя A6 (k = 1, 2, 4, 8, 16; случайный старт vs прототип)');
  lines.push('');
  lines.push('| Семейство | +k нейронов | +Параметров | Старт | Точность на семействе | Точность на clean | Сдвиги (+ / -) |');
  lines.push('|---|---:|---:|---|---:|---:|---:|');
  for (const fam of ['rot90', 'wide', 'narrow', 'thick']) {
    for (const k of ['1', '2', '4', '8', '16']) {
      for (const initMode of ['random', 'prototype'] as const) {
        const item = results.a6Expand[fam][k][initMode];
        lines.push(
          `| ${fam} | +${k} | +${item.addedParameters} | ${initMode} | ${pct(item.family.accuracy)} | ${pct(item.clean.accuracy)} | +${item.family.flipsFixed}/-${item.clean.flipsBroken} |`
        );
      }
    }
  }
  lines.push('');

  lines.push('## 5. Обучение с нуля с аугментацией A7 (все семейства и «без одного семейства»)');
  lines.push('');
  lines.push('| Вариант | clean | narrow | wide | rot45 | rot90 | shear | thick | Время (с) |');
  lines.push('|---|---:|---:|---:|---:|---:|---:|---:|---:|');
  for (const v of Object.values<any>(results.a7Scratch)) {
    lines.push(
      `| ${v.variantName} | ${pct(v.scores.clean.accuracy)} | ${pct(v.scores.narrow.accuracy)} | ${pct(v.scores.wide.accuracy)} | ${pct(v.scores.rot45.accuracy)} | ${pct(v.scores.rot90.accuracy)} | ${pct(v.scores.shear.accuracy)} | ${pct(v.scores.thick.accuracy)} | ${v.timeSec.toFixed(1)} |`
    );
  }
  lines.push('');

  lines.push('## 6. Отсечение не-цифр (A8: MaxProb, Energy, 11-й класс)');
  lines.push('');
  lines.push(`Калибровка порога 95% TPR выполнена на \`val_clean\`. 11-й класс обучен исключительно на \`replay_clean + ood_noise_val\` (каракули и Fashion-MNIST на обучении 11-го класса не использовались).`);
  lines.push('');
  lines.push('| Детектор | Точность на принятых clean | AUROC noise | FPR@95 noise | AUROC scribble | FPR@95 scribble | AUROC fashion | FPR@95 fashion |');
  lines.push('|---|---:|---:|---:|---:|---:|---:|---:|');
  for (const det of Object.values<any>(results.a8Ood.detectors)) {
    lines.push(
      `| ${det.method} | ${pct(det.acceptedDigitAccuracy)} | ${det.ood.noise.auroc.toFixed(3)} | ${pct(det.ood.noise.fprAt95Tpr, 1)} | ${det.ood.scribble.auroc.toFixed(3)} | ${pct(det.ood.scribble.fprAt95Tpr, 1)} | ${det.ood.fashion.auroc.toFixed(3)} | ${pct(det.ood.fashion.fprAt95Tpr, 1)} |`
    );
  }
  lines.push('');

  if (results.cwsrBenchmark) {
    const hp = results.cwsrBenchmark.hyperparamsValSelected;
    lines.push('## 7. Замкнутый аналитический метод CWSR (уравнения 4 и 6, 0 эпох SGD)');
    lines.push('');
    lines.push(
      `Подбор гиперпараметров строго на \`val_clean + val_narrow\`: \`ratio=${hp.ratio}\`, \`gamma=${hp.gamma}\`, \`boost=${hp.boost}\` (ранг главного подпространства \`r_prin = 8\`).`
    );
    lines.push('');
    lines.push(
      '| Семейство | A0 | CWSR Eq.6 сем. | CWSR Eq.6 clean | Eq.6 сдвиги (+ / -) | Eq.6 время (мс) | CWSR Top-50 сем. | CWSR Top-50 clean |'
    );
    lines.push('|---|---:|---:|---:|---:|---:|---:|---:|');
    for (const fam of ['narrow', 'wide', 'rot45', 'rot90', 'shear', 'thick']) {
      const f = results.cwsrBenchmark.families[fam];
      if (!f) continue;
      lines.push(
        `| ${fam} | ${pct(f.baselineFamilyAcc)} | ${pct(f.cwsrFullEq6.family.accuracy)} | ${pct(
          f.cwsrFullEq6.clean.accuracy
        )} | +${f.cwsrFullEq6.family.flipsFixed ?? 0}/-${f.cwsrFullEq6.clean.flipsBroken ?? 0} | ${f.cwsrFullEq6.timeMs.toFixed(
          1
        )} | ${pct(f.cwsrTop50.family.accuracy)} | ${pct(f.cwsrTop50.clean.accuracy)} |`
      );
    }
    lines.push('');
  }

  lines.push('## 8. Отклонения от задания `AGENT_BRIEF_27d31f01.md` (поимённо)');
  lines.push('');
  lines.push('1. **Собственная сеть и генератор вместо внешних `weights_original.npz` и `datasets_pack.npz`**: по указанию заказчика («делай свой стенд и свою сеть») эксперимент проведён на обученной нами эталонной сети `mlp-784-64-10` (97.58% на MNIST test) и детерминированном генераторе `experiment/distortions.ts` (`ood_fashion` взят из реального архива Fashion-MNIST `t10k-images-idx3-ubyte.gz`).');
  lines.push('2. **Среда исполнения (`Node.js / tsx` вместо Python/PyTorch)**: в песочнице отсутствует `pip`/`numpy`/`torch`, поэтому обучение и прогон выполнены на TypeScript (`npx tsx experiment/run_all.ts`), при наличии эквивалентных Python-скриптов `train/train_reference.py` и `experiment/distortions.py`.');
  lines.push('3. **Подмножество семейств для A6**: в A6 подробно замерены 4 семейства (`rot90`, `wide`, `narrow`, `thick`) с акцентом на `rot90` и `wide`, где исходных признаков `W1` недостаточно.');
  lines.push('4. **Токены агента в A5**: вместо внешнего LLM-вызова в цикле реализованы детерминированный аналитический отбор `A5a` (0 оптимизаторов) и градиентный отбор `A5b` (зафиксированы шаги, бюджет и время в `experiment/a5_log.md`).');

  fs.writeFileSync(path.join(root, 'report.md'), lines.join('\n') + '\n', 'utf-8');
  console.log('Wrote report.md');
}

main();
