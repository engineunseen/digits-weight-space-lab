import fs from 'node:fs';
import path from 'node:path';

function pct(v: number, digits = 2): string {
  return `${(v * 100).toFixed(digits)}%`;
}

function main() {
  const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
  const results = JSON.parse(fs.readFileSync(path.join(root, 'results_v3.json'), 'utf-8'));

  const lines: string[] = [];
  lines.push('# Отчёт Стенд 3.1: Базовая мульти-доменная CNN 64×64 (16→32→48→96→11) и 4 живые модели');
  lines.push('');
  lines.push(`- **1. Базовая CNN**: \`${results.patientModel.id}\` (\`${results.patientModel.architecture}\`), \`${results.patientModel.parameters}\` параметров`);
  lines.push(`- **Наивный контроль (v2.0)**: \`${results.naiveControlModel.id}\` (\`${results.naiveControlModel.architecture}\`), \`${results.naiveControlModel.parameters}\` параметров`);
  lines.push(`- **Точность Базовой CNN на test_clean (n=10 000)**: **${pct(results.patientModel.testCleanAccuracy)}**`);
  lines.push(`- **Время бенчмарка**: \`${results.runtime.totalWallTimeSeconds} s\`, \`${results.runtime.nodeVersion}\``);
  lines.push('');

  lines.push('## 1. Базовая CNN 3.1 против Наивного контроля (n=10 000 на семейство)');
  lines.push('');
  lines.push('| Семейство | Наивный контроль | Базовая CNN 3.1 | Сдвиги (+ / -) | McNemar p |');
  lines.push('|---|---:|---:|---:|---:|');
  for (const [fam, refRep] of Object.entries<any>(results.referenceCurves)) {
    const naiveRep = results.naiveControlCurves[fam];
    lines.push(
      `| ${fam} | ${pct(naiveRep.accuracy)} | **${pct(refRep.accuracy)}** | +${refRep.flipsFixed}/-${refRep.flipsBroken} | ${refRep.mcnemarP < 1e-12 ? '<1e-12' : refRep.mcnemarP.toExponential(2)} |`
    );
  }
  lines.push('');

  lines.push('## 2. Класс 10 «Вне класса» (OOD-отклонение: шум, каракули, слепые спирографы, Fashion-MNIST)');
  lines.push('');
  lines.push('| Детектор | AUROC noise | AUROC scribble | AUROC blind_scribble | AUROC fashion | Top-1 Class-10 (blind_scribble) |');
  lines.push('|---|---:|---:|---:|---:|---:|');
  for (const det of results.a8Ood.detectors) {
    const blindTop1 = det.top1Rejection?.blindScribble !== undefined ? pct(det.top1Rejection.blindScribble, 1) : '—';
    lines.push(
      `| ${det.method} | ${det.noise.auroc.toFixed(3)} | ${det.scribble.auroc.toFixed(3)} | ${det.blindScribble.auroc.toFixed(3)} | ${det.fashion.auroc.toFixed(3)} | ${blindTop1} |`
    );
  }
  lines.push('');

  const r = results.rot90Challenge;
  lines.push('## 3. Экстремальный сдвиг +90° (rot90) поверх Базовой CNN 3.1');
  lines.push('');
  lines.push(`- Точность 1. Базовой CNN на \`rot90\`: **${pct(r.baselineRot90Acc)}**`);
  lines.push('');
  lines.push('| Метод | rot90 (n=10 000) | test_clean | Сдвиги rot90 / clean | Время |');
  lines.push('|---|---:|---:|---:|---:|');
  lines.push(`| A1 (Только голова, ${r.A1.changedWeights} весов) | ${pct(r.A1.family.accuracy)} | ${pct(r.A1.clean.accuracy)} | +${r.A1.family.flipsFixed}/-${r.A1.clean.flipsBroken} | ${r.A1.timeSec.toFixed(2)}s |`);
  lines.push(`| **2. Дообучение SGD A2 (Весь CNN, ${r.A2.changedWeights} весов)** | ${pct(r.A2.family.accuracy)} | ${pct(r.A2.clean.accuracy)} | +${r.A2.family.flipsFixed}/-${r.A2.clean.flipsBroken} | ${r.A2.timeSec.toFixed(2)}s |`);
  lines.push(`| A5b (Точечно 50 синапсов) | ${pct(r.A5b.family.accuracy)} | ${pct(r.A5b.clean.accuracy)} | +${r.A5b.family.flipsFixed}/-${r.A5b.clean.flipsBroken} | ${r.A5b.timeSec.toFixed(2)}s |`);
  lines.push(`| **3. Правка весов CWSR Eq.6 (0 эпох, ${r.cwsrFullEq6.changedWeights} весов)** | **${pct(r.cwsrFullEq6.family.accuracy)}** | ${pct(r.cwsrFullEq6.clean.accuracy)} | +${r.cwsrFullEq6.family.flipsFixed}/-${r.cwsrFullEq6.clean.flipsBroken} | ${r.cwsrFullEq6.timeMs.toFixed(1)} ms |`);
  lines.push(`| **4. Рост +16 нейронов (h=96→112)** | **${pct(r.a6Proto16.family.accuracy)}** | ${pct(r.a6Proto16.clean.accuracy)} | +${r.a6Proto16.family.flipsFixed}/-${r.a6Proto16.clean.flipsBroken} | ${r.a6Proto16.timeSec.toFixed(2)}s |`);
  lines.push('');
  lines.push('### Сохранность навыков при добавлении +90°');
  lines.push('');
  lines.push('| Модель | clean | narrow | squashed | rot45 | blind OOD | rot90 |');
  lines.push('|---|---:|---:|---:|---:|---:|---:|');
  const nativeOod = results.a8Ood.detectors.find((d: any) => String(d.method).includes('Native Class-11'));
  lines.push(`| 1. Базовая CNN | ${pct(results.referenceCurves.clean.accuracy)} | ${pct(results.referenceCurves.narrow.accuracy)} | ${pct(results.referenceCurves.squashed.accuracy)} | ${pct(results.referenceCurves.rot45.accuracy)} | ${nativeOod?.top1Rejection?.blindScribble !== undefined ? pct(nativeOod.top1Rejection.blindScribble, 1) : '—'} | ${pct(r.baselineRot90Acc)} |`);
  lines.push(`| 2. Дообучение SGD | ${pct(r.A2.clean.accuracy)} | ${r.A2.narrowAccuracy !== undefined ? pct(r.A2.narrowAccuracy) : '—'} | ${r.A2.squashedAccuracy !== undefined ? pct(r.A2.squashedAccuracy) : '—'} | ${r.A2.rot45Accuracy !== undefined ? pct(r.A2.rot45Accuracy) : '—'} | ${r.A2.blindScribbleRejectRate !== undefined ? pct(r.A2.blindScribbleRejectRate, 1) : '—'} | ${pct(r.A2.family.accuracy)} |`);
  lines.push(`| 3. Правка весов CWSR | ${pct(r.cwsrFullEq6.clean.accuracy)} | ${r.cwsrFullEq6.narrowAccuracy !== undefined ? pct(r.cwsrFullEq6.narrowAccuracy) : '—'} | ${r.cwsrFullEq6.squashedAccuracy !== undefined ? pct(r.cwsrFullEq6.squashedAccuracy) : '—'} | ${r.cwsrFullEq6.rot45Accuracy !== undefined ? pct(r.cwsrFullEq6.rot45Accuracy) : '—'} | ${pct(r.cwsrFullEq6.blindScribbleRejectRate, 1)} | **${pct(r.cwsrFullEq6.family.accuracy)}** |`);
  lines.push(`| 4. Рост +16 нейронов | ${pct(r.a6Proto16.clean.accuracy)} | ${r.a6Proto16.narrowAccuracy !== undefined ? pct(r.a6Proto16.narrowAccuracy) : '—'} | ${r.a6Proto16.squashedAccuracy !== undefined ? pct(r.a6Proto16.squashedAccuracy) : '—'} | ${r.a6Proto16.rot45Accuracy !== undefined ? pct(r.a6Proto16.rot45Accuracy) : '—'} | ${pct(r.a6Proto16.blindScribbleRejectRate, 1)} | **${pct(r.a6Proto16.family.accuracy)}** |`);

  fs.writeFileSync(path.join(root, 'report.md'), lines.join('\n') + '\n', 'utf-8');
  console.log('Wrote Stand 3.1 report.md');
}

main();
