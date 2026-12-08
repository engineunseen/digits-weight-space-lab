import fs from 'node:fs';
import path from 'node:path';

function pct(v: number, digits = 2): string {
  return `${(v * 100).toFixed(digits)}%`;
}

function main() {
  const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
  const results = JSON.parse(fs.readFileSync(path.join(root, 'results_v2.json'), 'utf-8'));

  const lines: string[] = [];
  lines.push('# Отчёт Стенд 2.0: Свёрточный эталон CNN 64×64 (11 классов) и ремонт весов');
  lines.push('');
  lines.push(`- **Эталон (пациент A0)**: \`${results.patientModel.id}\`, \`${results.patientModel.parameters}\` параметров`);
  lines.push(`- **Точность на test_clean (n=10 000)**: **${pct(results.patientModel.testCleanAccuracy)}**`);
  lines.push(`- **Время прогона экспериментов**: \`${results.runtime.totalWallTimeSeconds} s\`, \`${results.runtime.nodeVersion}\``);
  lines.push('');

  lines.push('## Класс 1. Эталонный классификатор A0 (кривые поломки)');
  lines.push('');
  lines.push('| Семейство | Точность (n=10 000) | Уверенность на ошибках |');
  lines.push('|---|---:|---:|');
  for (const [fam, rep] of Object.entries<any>(results.breakageCurves)) {
    lines.push(`| ${fam} | ${pct(rep.accuracy)} | ${pct(rep.errorMeanConfidence, 1)} |`);
  }
  lines.push('');

  lines.push('## Класс 2. Классика: дообучение (A1 голова vs A2 полный CNN vs A3 случайный)');
  lines.push('');
  lines.push('| Семейство | A1 сем. | A1 clean | A1 сдвиги | A2 сем. | A2 clean | A2 время (с) | A3 сем. |');
  lines.push('|---|---:|---:|---:|---:|---:|---:|---:|');
  for (const [fam, row] of Object.entries<any>(results.classicRepair)) {
    lines.push(
      `| ${fam} | ${pct(row.A1.family.accuracy)} | ${pct(row.A1.clean.accuracy)} | +${row.A1.family.flipsFixed}/-${row.A1.clean.flipsBroken} | ${pct(row.A2.family.accuracy)} | ${pct(row.A2.clean.accuracy)} | ${row.A2.timeSec.toFixed(2)} | ${pct(row.A3.family.accuracy)} |`
    );
  }
  lines.push('');

  lines.push('## Класс 3. ИИ-эксперт / Точечный отбор A5b (50 синапсов головы)');
  lines.push('');
  lines.push('| Семейство | Бюджет | Точность сем. | Точность clean | Сдвиги (+ / -) | Время (с) |');
  lines.push('|---|---:|---:|---:|---:|---:|');
  for (const [fam, row] of Object.entries<any>(results.sparseExpertA5)) {
    lines.push(
      `| ${fam} | ${row.budget} | ${pct(row.family.accuracy)} | ${pct(row.clean.accuracy)} | +${row.family.flipsFixed}/-${row.clean.flipsBroken} | ${row.timeSec.toFixed(3)} |`
    );
  }
  lines.push('');

  lines.push('## Класс 4. Математика: Замкнутый CWSR (Eq. 4 + Eq. 6, 0 эпох SGD)');
  lines.push('');
  lines.push('| Семейство | A0 | CWSR Eq.6 сем. | CWSR Eq.6 clean | Сдвиги (+ / -) | Время (мс) | CWSR Top-50 сем. |');
  lines.push('|---|---:|---:|---:|---:|---:|---:|');
  for (const [fam, row] of Object.entries<any>(results.cwsrResults)) {
    lines.push(
      `| ${fam} | ${pct(row.baselineFamilyAcc)} | ${pct(row.cwsrFullEq6.family.accuracy)} | ${pct(row.cwsrFullEq6.clean.accuracy)} | +${row.cwsrFullEq6.family.flipsFixed}/-${row.cwsrFullEq6.clean.flipsBroken} | ${row.cwsrFullEq6.timeMs.toFixed(1)} | ${pct(row.cwsrTop50.family.accuracy)} |`
    );
  }
  lines.push('');

  const a6 = results.a6Expand.rot90_proto_16;
  lines.push('## Класс 5. Расширение архитектуры (+16 нейронов) и OOD «Не цифра»');
  lines.push('');
  lines.push(
    `- **A6 (+16 прототип-нейронов на rot90)**: \`${pct(a6.baselineRot90Acc)} → ${pct(a6.family.accuracy)}\` (clean \`${pct(a6.clean.accuracy)}\`, +${a6.addedParameters} параметров, \`${a6.timeSec.toFixed(2)}s\`)`
  );
  lines.push('');
  lines.push('| Детектор OOD | AUROC noise | FPR@95 noise | AUROC scribble | FPR@95 scribble | AUROC fashion | FPR@95 fashion |');
  lines.push('|---|---:|---:|---:|---:|---:|---:|');
  for (const det of results.a8Ood.detectors) {
    lines.push(
      `| ${det.method} | ${det.noise.auroc.toFixed(3)} | ${pct(det.noise.fprAt95, 1)} | ${det.scribble.auroc.toFixed(3)} | ${pct(det.scribble.fprAt95, 1)} | ${det.fashion.auroc.toFixed(3)} | ${pct(det.fashion.fprAt95, 1)} |`
    );
  }

  fs.writeFileSync(path.join(root, 'report.md'), lines.join('\n') + '\n', 'utf-8');
  console.log('Wrote Stand 2.0 report.md');
}

main();
