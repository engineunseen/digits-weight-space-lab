import React, { useEffect, useMemo, useState } from 'react';
import { Copy, Check, FileText, BookOpen, ExternalLink, Terminal } from 'lucide-react';
import { nf, TranslationDict } from '../i18n/translations';
import { ExperimentResultsV3, Locale, ModelManifest, NetworkStateEntry } from '../types/manifest';
import paperRTestPreviewRaw from '../data/paper_rtest_preview.json';

interface PaperTabProps {
  t: TranslationDict;
  locale: Locale;
  manifest: ModelManifest;
}

interface PreviewSample {
  slotId: string;
  block: string;
  trueLabel: number;
  preds: Record<string, { pred: number; conf: number }>;
  hex64: string;
}

const PAPER_RTEST_PREVIEW = paperRTestPreviewRaw as PreviewSample[];

const ZERO_SGD_SLOTS = new Set([
  'exp_llm_direct',
  'exp_llm_interactive',
  'exp_llm_interactive_plus',
  'exp_cwsr',
]);

function hex64ToDataUrl(hex64: string): string {
  if (typeof document === 'undefined' || hex64.length < 4096) return '';
  const canvas = document.createElement('canvas');
  canvas.width = 64;
  canvas.height = 64;
  const ctx = canvas.getContext('2d');
  if (!ctx) return '';
  const img = ctx.createImageData(64, 64);
  const data = img.data;
  for (let i = 0; i < 4096; i++) {
    const nib = parseInt(hex64[i], 16);
    const v = Number.isNaN(nib) ? 0 : Math.round((nib / 15) * 255);
    const o = i * 4;
    data[o] = v;
    data[o + 1] = v;
    data[o + 2] = v;
    data[o + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return canvas.toDataURL('image/png');
}

export const PaperTab: React.FC<PaperTabProps> = ({ t, locale, manifest }) => {
  const [results, setResults] = useState<ExperimentResultsV3 | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [copiedLatex, setCopiedLatex] = useState<boolean>(false);
  const [copiedMd, setCopiedMd] = useState<boolean>(false);
  const [copiedPrompt, setCopiedPrompt] = useState<boolean>(false);

  useEffect(() => {
    let active = true;
    setLoading(true);
    fetch('/results.json', { cache: 'no-store' })
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then((data: ExperimentResultsV3) => {
        if (active) setResults(data);
      })
      .catch(() => {
        if (active) setResults(null);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [manifest.generatedAt]);

  const pct = (v?: number | null, digits = 1) =>
    v === undefined || v === null
      ? '—'
      : `${nf(v * 100, locale, { minimumFractionDigits: digits, maximumFractionDigits: digits })}%`;

  const pctEn = (v?: number | null, digits = 1) =>
    v === undefined || v === null ? '--' : `${(v * 100).toFixed(digits)}\\%`;

  const fmtP = (p?: number) => {
    if (p === undefined) return '—';
    if (p < 1e-4) return p.toExponential(2);
    return nf(p, locale, { minimumFractionDigits: 4, maximumFractionDigits: 4 });
  };

  const fmtPEn = (p?: number) => {
    if (p === undefined) return '--';
    if (p < 1e-4) return `$${p.toExponential(2).replace('e-', ' \\times 10^{-')}}$`;
    return `$${p.toFixed(4)}$`;
  };

  const fmtFlops = (flops?: number | null) => {
    if (flops === undefined || flops === null || flops === 0) return '0 SGD FLOPs';
    if (flops >= 1e9) return `${nf(flops / 1e9, locale, { maximumFractionDigits: 2 })} GFLOPs`;
    if (flops >= 1e6) return `${nf(flops / 1e6, locale, { maximumFractionDigits: 1 })} MFLOPs`;
    return nf(flops, locale);
  };

  const repairModels = results?.repairRChallenge?.models ?? {};
  const tuning = results?.repairRChallenge?.tuning;

  const slotRows = useMemo(() => {
    return manifest.states.map((st: NetworkStateEntry) => {
      const m = repairModels[st.id];
      return { st, m };
    });
  }, [manifest.states, repairModels]);

  const bestOverallId = useMemo(() => {
    return slotRows.reduce<string | null>((best, { st, m }) => {
      if (!m) return best;
      if (!best) return st.id;
      return m.rTest.accuracy > (repairModels[best]?.rTest.accuracy ?? -1) ? st.id : best;
    }, null);
  }, [slotRows, repairModels]);

  const bestWeightSpaceId = useMemo(() => {
    return slotRows.reduce<string | null>((best, { st, m }) => {
      if (!m || !ZERO_SGD_SLOTS.has(st.id)) return best;
      if (!best) return st.id;
      return m.rTest.accuracy > (repairModels[best]?.rTest.accuracy ?? -1) ? st.id : best;
    }, null);
  }, [slotRows, repairModels]);

  const previewItems = useMemo(() => {
    return PAPER_RTEST_PREVIEW.map((item) => ({
      ...item,
      dataUrl: hex64ToDataUrl(item.hex64),
    }));
  }, []);

  const baseM = repairModels['baseline'];
  const directM = repairModels['exp_llm_direct'];
  const inter1M = repairModels['exp_llm_interactive'];
  const inter2M = repairModels['exp_llm_interactive_plus'];
  const cwsrM = repairModels['exp_cwsr'];
  const growthM = repairModels['exp_growth'];
  const sgdM = repairModels['exp_sgd'];

  const isRu = locale === 'ru';
  const isUk = locale === 'uk';

  const academicHandoffPrompt = useMemo(() => {
    const interRTest = inter2M ? `${(inter2M.rTest.accuracy * 100).toFixed(1)}% (${inter2M.rTest.correct}/${inter2M.rTest.n})` : '68.8% (33/48)';
    const interDw = inter2M?.changedWeights ?? 117;
    const cwsrRTest = cwsrM ? `${(cwsrM.rTest.accuracy * 100).toFixed(1)}% (${cwsrM.rTest.correct}/${cwsrM.rTest.n})` : '50.0% (24/48)';
    const cwsrOod = cwsrM ? `${(cwsrM.domainMetrics.blindOod * 100).toFixed(1)}%` : '85.7%';
    const growthRTest = growthM ? `${(growthM.rTest.accuracy * 100).toFixed(1)}% (${growthM.rTest.correct}/${growthM.rTest.n})` : '75.0% (36/48)';
    const sgdRTest = sgdM ? `${(sgdM.rTest.accuracy * 100).toFixed(1)}% (${sgdM.rTest.correct}/${sgdM.rTest.n})` : '83.3% (40/48)';
    const sgdOod = sgdM ? `${(sgdM.domainMetrics.blindOod * 100).toFixed(1)}%` : '81.6%';
    const sgdRot45 = sgdM ? `${(sgdM.domainMetrics.rot45 * 100).toFixed(1)}%` : '87.1%';
    const growthRot45 = growthM ? `${(growthM.domainMetrics.rot45 * 100).toFixed(1)}%` : '92.0%';

    if (isRu) {
      return `Ты — старший научный соавтор и рецензент ML/Vision-публикаций (уровень TMLR, NeurIPS/ICLR Workshops, IEEE TNNLS, Zenodo/arXiv). Помоги превратить рабочий препринт нашего открытого GitHub-стенда UNSEEN ENGINE × ATDIGIT (версия ${t.appVersion}) в публикацию академического уровня.

КОНТЕКСТ, РЕПОЗИТОРИЙ И АВТОРСКАЯ ЛИНИЯ:
- Автор: Andrew Turtsevych (Andrii G. Turtsevych, ORCID: 0009-0006-3537-2332), UNSEEN ENGINE (NVIDIA Inception) × ATDIGIT Research Lab (30k AI community).
- Материалы репозитория для проверки: REPRODUCE.md, MODEL_CARD.md, public/manifest.json (7 SHA-256), results.json, data/repair_set_R.json (n=130) и код расчётов в train_v3/ и experiment_v3/.
- Продолжаем две линии: (1) прямая безградиентная правка весов [Takehi et al., MIT CSAIL, Nov 2026]; (2) аналитическая проекция CWSR в нуль-пространство ковариации [Turtsevych, 2026] и физико-математический аппарат локализации микродефектов обратной решётки [Barabash, Sidorenko, Turtsevich, 1995/1997].
- Главное отличие от [Takehi et al., 2026]: перенос с игрушечных 2-слойных MLP на практическую 77 611-параметрическую 64×64 Depthwise-Separable Vision CNN с нативным 11-классовым OOD-детектором (Класс 10), демонстрацией жёсткой «слепой зоны» зрения (96,71% MNIST → 10,4% на пунктирных почтовых рамках), четырьмя барьерами anti-leakage и честным сравнением с CWSR, ростом +16 и SGD.

ВЕРИФИЦИРОВАННЫЕ НА СТЕНДЕ ДАННЫЕ (7/7 SHA-256, R_train=82, строго отложенный R_test=48):
- 1. Base CNN (seed=42, 77 611 весов): MNIST 96.71%, Blind OOD 88.8%, R_test 10.4% (5/48; Б1..Б4: 9%/8%/17%/8%).
- 2. Gemini 4 Hydrogen (0 SGD, ΔW=78): R_test 56.3% (27/48, +23/-1, p=2.98e-6), MNIST 97.39%, Blind OOD 52.9%.
- 3. Интерактив Раунд 1 (0 SGD, ΔW=97): R_test 60.4% (29/48, +25/-1, p=8.05e-7), MNIST 96.29%, Blind OOD 57.7%.
- 4. Интерактив Раунд 2+ [ЛИДЕР ПРОСТРАНСТВА ВЕСОВ, 0 SGD, ΔW=${interDw}]: R_test ${interRTest} (+28/-0, p=7.45e-9; Б1=91%, Б2=50%, Б3=67%, Б4=69%), MNIST 96.29%, Blind OOD 65.8%.
- 5. Замкнутая CWSR P_⊥ (0 SGD, 0.052 с, ΔW=420, r_prin=3/96): R_test ${cwsrRTest} (+19/-0, p=3.81e-6), MNIST 95.87%, Blind OOD ${cwsrOod}.
- 6. Структурный рост +16 на замороженной базе (ΔW=12 480, 6.2 с): R_test ${growthRTest} (+32/-1, p=7.92e-9), MNIST 96.93%, Blind OOD 87.2%, Rot ±45° ${growthRot45}.
- 7. Полное дообучение SGD/Adam [ЛИДЕР ОБЩЕГО БЛОКА, ΔW=68 971 (88.9% сети), 62.9 с]: R_test ${sgdRTest} (+37/-2, p=2.84e-9), MNIST 97.01% (+134/-104 флипов), но Blind OOD проседает до ${sgdOod}, а Rot ±45° — до ${sgdRot45}.

ЧТО ОТ ТЕБЯ ТРЕБУЕТСЯ:
1. Подчеркни дуальную научную ценность и честную калибровку:
   - Почему Интерактив 4+ (68.8%, 117 весов, 0 SGD) не побил SGD (83.3%, 68 971 вес), и как эта декомпозиция (потолок W_head +6.2 п.п. от ёмкости FC1 в Росте +16 и +8.3 п.п. от разморозки Conv1–Conv3 в SGD) — главное открытие без преувеличений.
   - Закрепи научный приоритет следующего математического метода, выросшего из разрыва 18.8 п.п. между Слотом 4+ (68.8%) и изотропной CWSR Слота 5 (50.0%): **Asymmetric OOD-Constrained CWSR-QP** (Eq. 2: взвешенная матрица защиты OOD-детекторов Γ_OOD и явные выпуклые неравенства на предел просадки Blind OOD и sCVaR внутри нуль-пространства P_⊥, защищающие нейроны вроде j15/j75/j87). На данном этапе это честно фиксируется как выведенная формализация для следующего эксперимента, а не «запущенный 8-й слот».
2. Оформи полную LaTeX-структуру (используй экспортируемый .tex из вкладки «Статья»): проверь ссылки на Таблицы 1–3 и Рисунки 1–3 (сетка R_test, Парето-фронт, траектория Б1–Б4).
3. Доработай раздел Limitations & Future Work (Stage C): (а) программная мульти-авторская генерация на базе EMNIST/USPS + пунктирных сеток (n = 500–1 000, >= 3 сида) для массовой слепой проверки без смещения одного автора, плюс (б) >= 5–10 живых независимых авторов (n >= 300 через JSON-пакет стенда) и (в) 3 самых жёстких вопроса рецензента с готовыми ответами по цифрам стенда.`;
    }

    return `You are a senior ML/Vision academic co-author and peer reviewer (TMLR, NeurIPS/ICLR Workshops, IEEE TNNLS, Zenodo/arXiv). Help polish our UNSEEN ENGINE × ATDIGIT Research Lab working manuscript from our open GitHub stand (${t.appVersion}) into an archival paper.

RESEARCH LINEAGE, REPOSITORY & NOVELTY:
- Author: Andrew Turtsevych (Andrii G. Turtsevych, ORCID: 0009-0006-3537-2332), UNSEEN ENGINE (NVIDIA Inception) × ATDIGIT Research Lab.
- Repository artifacts to audit: REPRODUCE.md, MODEL_CARD.md, public/manifest.json (7 SHA-256), results.json, data/repair_set_R.json (n=130), and scripts in train_v3/ and experiment_v3/.
- Continues (1) zero-SGD weight-space programming [Takehi et al., MIT CSAIL, Nov 2026], (2) closed-form CWSR null-space projection [Turtsevych, 2026], and (3) condensed-matter reciprocal-lattice defect localization [Barabash, Sidorenko, Turtsevich, 1995/1997].
- Novelty over Takehi et al.: scales from toy 2-layer MLPs to a 77,611-parameter 64×64 Depthwise-Separable Vision CNN with native Class-10 OOD detection, exposes sharp vision blind spots (96.71% MNIST → 10.4% under postal-grid interference), enforces four anti-leakage barriers, and benchmarks against closed-form CWSR, +16 Growth, and Full SGD.

VERIFIED BENCHMARK METRICS (7/7 SHA-256, R_train=82, held-out R_test=48):
- 1. Base CNN (seed=42): MNIST 96.71%, Blind OOD 88.8%, R_test 10.4% (5/48; b1–b4: 9%/8%/17%/8%).
- 2. Gemini 4 Hydrogen (0 SGD, ΔW=78): R_test 56.3% (27/48), MNIST 97.39%, Blind OOD 52.9%.
- 3. Interactive R1 (0 SGD, ΔW=97): R_test 60.4% (29/48), MNIST 96.29%, Blind OOD 57.7%.
- 4. Interactive R2+ [0-SGD WEIGHT-SPACE LEADER, ΔW=${interDw}]: R_test ${interRTest} (+28/-0, p=7.45e-9; b1=91%, b2=50%, b3=67%, b4=69%), MNIST 96.29%, Blind OOD 65.8%.
- 5. CWSR P_⊥ (0 SGD, 0.052s, ΔW=420): R_test ${cwsrRTest} (+19/-0, p=3.81e-6), MNIST 95.87%, Blind OOD ${cwsrOod}.
- 6. +16 Growth (frozen base, ΔW=12,480, 6.2s): R_test ${growthRTest}, MNIST 96.93%, Blind OOD 87.2%, Rot ±45° ${growthRot45}.
- 7. Full SGD [OVERALL LEADER, ΔW=68,971 (88.9%), 62.9s]: R_test ${sgdRTest}, MNIST 97.01% (+134/-104 churn), yet slips on Blind OOD (${sgdOod}) and Rot ±45° (${sgdRot45}).

DELIVERABLES NEEDED FROM YOU:
1. Frame the exact linear-head separability decomposition (68.8% -> 75.0% -> 83.3%) and SGD's OOD/Rot±45° regression transparently without overclaiming.
2. Stake formal priority on the next-generation mathematical formulation born from the 18.8 pp selectivity gap between Slot 4+ (68.8%) and isotropic-ridge Slot 5 CWSR (50.0%): **Asymmetric OOD-Constrained CWSR-QP** (Eq. 2: replacing scalar γI with a per-neuron OOD preservation matrix Γ_OOD plus explicit convex inequality bounds on Blind OOD and sCVaR tail degradation inside P_⊥, protecting pure OOD units like j15/j75/j87). Keep this clearly framed as our derived next formulation rather than an already-run Slot 8.
3. Refine the exported LaTeX manuscript (with Tables 1–3 and Figures 1–3) and strengthen Limitations & Stage C using (a) programmatic multi-writer EMNIST/USPS postal-grid scaling (n = 500–1,000 across >= 3 seeds) plus (b) >= 5–10 unseen human writers (>= 300 fresh samples via the stand JSON batch suite), alongside top-3 anticipated reviewer objections & data-backed rebuttals.`;
  }, [t.appVersion, inter2M, cwsrM, growthM, sgdM, isRu]);

  const buildLatexSource = () => {
    const texRows = slotRows
      .map(({ st, m }) => {
        const name = st.labels.en.replace('&', '\\&').replace('+', '$+$');
        const tag =
          st.id === bestWeightSpaceId
            ? ' \\textbf{[0-SGD Leader]}'
            : st.id === bestOverallId
            ? ' \\textbf{[Overall]}'
            : '';
        const dw = m ? `${m.changedWeights}` : '--';
        const rt = m ? `${m.rTest.correct}/${m.rTest.n} (${pctEn(m.rTest.accuracy, 1)})` : '--';
        const flips =
          st.id === 'baseline' || !m
            ? '--'
            : `$+${m.rTest.flipsFixed ?? 0}/-${m.rTest.flipsBroken ?? 0}$`;
        const pval = st.id === 'baseline' || !m ? '--' : fmtPEn(m.rTest.mcnemarP);
        const mn = m ? pctEn(m.mnistTest.accuracy, 2) : '--';
        const bo = m ? pctEn(m.domainMetrics.blindOod, 1) : '--';
        const tm = m ? `${m.timeSec.toFixed(2)}\\text{ s}` : '--';
        return `${name}${tag} & ${dw} & ${rt} & ${flips} & ${pval} & ${mn} & ${bo} & ${tm} \\\\`;
      })
      .join('\n');

    const domRows = slotRows
      .map(({ st, m }) => {
        const name = st.labels.en.replace('&', '\\&').replace('+', '$+$');
        if (!m) return `${name} & -- & -- & -- & -- & -- & -- & -- \\\\`;
        const d = m.domainMetrics;
        const b = m.rTest.perBlock;
        return `${name} & ${pctEn(d.clean, 2)} & ${pctEn(d.narrow, 1)} & ${pctEn(d.squashed, 1)} & ${pctEn(d.rot45, 1)} & ${pctEn(d.thick, 1)} & ${pctEn(d.noiseOod, 1)} & ${pctEn(b.b1?.accuracy, 0)}/${pctEn(b.b2?.accuracy, 0)}/${pctEn(b.b3?.accuracy, 0)}/${pctEn(b.b4?.accuracy, 0)} \\\\`;
      })
      .join('\n');

    return `\\documentclass[11pt,a4paper]{article}
\\usepackage[utf8]{inputenc}
\\usepackage[T1]{fontenc}
\\usepackage{amsmath,amssymb,amsfonts}
\\usepackage{booktabs}
\\usepackage{array}
\\usepackage{geometry}
\\usepackage{hyperref}
\\usepackage{xcolor}
\\geometry{margin=0.9in}

\\hypersetup{
    colorlinks=true,
    linkcolor=blue!70!black,
    citecolor=blue!70!black,
    urlcolor=blue!70!black,
    pdftitle={Zero-Gradient Weight-Space Repair in Convolutional Vision: Interactive Synapse Surgery, Closed-Form CWSR, Structural Growth, and Full Fine-Tuning},
    pdfauthor={Andrew Turtsevych (Andrii G. Turtsevych)}
}

\\title{\\textbf{Zero-Gradient Weight-Space Repair in Convolutional Vision:\\\\Interactive Human--LLM Synapse Surgery, Closed-Form CWSR, Structural Growth, and Full SGD}}

\\author{
  \\textbf{Andrew Turtsevych (Andrii G. Turtsevych)}\\\\
  Founder \\& CEO, UNSEEN ENGINE (NVIDIA Inception Program Member) $\\cdot$ ATDIGIT Research Lab\\\\
  ORCID: \\href{https://orcid.org/0009-0006-3537-2332}{0009-0006-3537-2332} $\\cdot$ \\href{https://unseenengine.tech/}{unseenengine.tech} $\\cdot$ \\href{https://cwsr.unseenengine.tech/}{cwsr.unseenengine.tech} $\\cdot$ \\href{https://atdigit.tech/}{atdigit.tech}\\\\
  \\texttt{andrew@unseenengine.tech} $\\cdot$ \\texttt{turtsevych@gmail.com}
}

\\date{November 2026 (Working Preprint ${t.appVersion} — Pending Stage C Multi-Writer Validation)}

\\begin{document}
\\maketitle

\\begin{abstract}
Pre-trained vision classifiers frequently achieve high nominal test accuracy while collapsing on structured distribution shifts absent from synthetic augmentations. On a $77{,}611$-parameter $64\\times 64$ Depthwise-Separable CNN achieving ${baseM ? pctEn(baseM.mnistTest.accuracy, 2) : '96.71\\%'} on clean MNIST ($n=10{,}000$) and ${baseM ? pctEn(baseM.domainMetrics.blindOod, 1) : '88.8\\%'} blind Out-of-Range (OOD) rejection, presenting handwritten single digits inside dashed postal-index frames (Repair Set $R$, $n=130$; $R_{\\text{train}}=82$, strictly held-out $R_{\\text{test}}=48$) degrades Base CNN accuracy to ${baseM ? pctEn(baseM.rTest.accuracy, 1) : '10.4\\%'} (${baseM?.rTest.correct ?? 5}/${baseM?.rTest.n ?? 48}). Using a strictly two-stage, four-barrier zero-leakage protocol, we evaluate seven chronological interventions: (1) Base CNN, (2) Autonomous Gemini 4 Hydrogen ($0$ SGD), (3--4) Interactive Human+LLM Rounds 1 and 2+ ($0$ SGD, sealed prior to CWSR), (5) Closed-form Counterfactual Weight-Space Repair (CWSR, $0$ SGD, $0.052\\text{ s}$), (6) Frozen-Base $+16$ Structural Growth, and (7) Full Adam/SGD Fine-Tuning. Interactive Round 2+ is the \\emph{0-SGD Weight-Space Leader} at ${inter2M ? pctEn(inter2M.rTest.accuracy, 1) : '68.8\\%'} on held-out $R_{\\text{test}}$ ($+28/-0$, $p=7.45\\times 10^{-9}$) modifying only $117$ synapses ($0.15\\%$ of weights), while closed-form CWSR resolves $R_{\\text{test}}$ at ${cwsrM ? pctEn(cwsrM.rTest.accuracy, 1) : '50.0\\%'} ($+19/-0$, $p=3.81\\times 10^{-6}$) in $52\\text{ ms}$ while preserving ${cwsrM ? pctEn(cwsrM.domainMetrics.blindOod, 1) : '85.7\\%'} blind OOD rejection. Stage B establishes the \\emph{Overall Leader} under full backpropagation (${sgdM ? pctEn(sgdM.rTest.accuracy, 1) : '83.3\\%'}, $68{,}971$ modified weights) alongside frozen-base $+16$ growth (${growthM ? pctEn(growthM.rTest.accuracy, 1) : '75.0\\%'}, $87.2\\%$ OOD, $92.0\\%$ Rot $\\pm 45^\\circ$), decomposing the exact gap between linear-head calibration ($+58.4\\text{ pp}$), feature-capacity expansion ($+6.2\\text{ pp}$), and backbone plasticity ($+8.3\\text{ pp}$) at the cost of SGD's OOD (${sgdM ? pctEn(sgdM.domainMetrics.blindOod, 1) : '81.6\\%'}) and rotation (${sgdM ? pctEn(sgdM.domainMetrics.rot45, 1) : '87.1\\%'}) slippage.
\\end{abstract}

\\section{Introduction \\& Novelty vs.\\ Weight-Space Programming}
Neural perception modules face an acute \\emph{Weight-Space Repair Trilemma} when deployed outside nominal training regimes: (i) \\textbf{Cost and Drift under Full SGD}, where modifying nearly the entire parameter tensor perturbs nominal geometry; (ii) \\textbf{OOD Attraction under Heuristic Head Edits}; and (iii) \\textbf{Upstream Feature Separability Bounds}. Whereas Takehi et al.~\\cite{takehi2026sparks} pioneered direct LLM weight editing on toy 2-layer MLPs, our work extends weight-space programming to an auditable $77{,}611$-parameter $64\\times 64$ Depthwise-Separable Vision CNN with native 11-class OOD rejection, multi-domain affine certification ($4\\times 10\\text{k}$), closed-form CWSR null-space projection~\\cite{turtsevych2026cwsr}, and structural growth / SGD ceilings.

\\section{Experimental Architecture \\& Zero-Leakage Protocol}
All experiments share a frozen $64\\times 64\\to 44\\times 44$ COM-centered preprocessing pipeline and a $77{,}611$-parameter Depthwise-Separable CNN (\\texttt{Conv1 1->16 s2}, \\texttt{DW/PW 16->32}, \\texttt{DW/PW 32->48}, \\texttt{FC1 768->96 ReLU}, \\texttt{Head 96->11}). Repair Set $R$ ($n=130$) spans four blocks (\\texttt{b1} crisp dashed box, \\texttt{b2} faint dash, \\texttt{b3} freehand box, \\texttt{b4} bare angular postal digits) split strictly chronologically into $R_{\\text{train}}=82$ and held-out $R_{\\text{test}}=48$. Four anti-leakage barriers isolate Stage A ($1\\to 5$, $0$ SGD) from Stage B ($6\\to 7$).

\\section{Quantitative Results \\& Visual Figures (All 7 Models)}
\\begin{table}[h!]
\\centering
\\caption{Seven-model comparison on held-out $R_{\\text{test}}$ ($n=48$), MNIST ($10\\text{k}$), Blind OOD ($1\\text{k}$), and Cost. Dual leaders: Slot 4 is the 0-SGD Weight-Space Leader ($68.8\\%$); Slot 7 is the Overall Leader ($83.3\\%$).}
\\small
\\begin{tabular}{lccccccc}
\\toprule
\\textbf{Model} & $\\|\\Delta W\\|_0$ & $R_{\\text{test}}$ & \\textbf{Flips} & \\textbf{McNemar $p$} & \\textbf{MNIST 10k} & \\textbf{Blind OOD} & \\textbf{Time} \\\\
\\midrule
${texRows}
\\bottomrule
\\end{tabular}
\\end{table}

\\begin{table}[h!]
\\centering
\\caption{Multi-domain geometric retention ($4\\times 10\\text{k}$) and $R_{\\text{test}}$ block breakdown (\\texttt{b1/b2/b3/b4}).}
\\small
\\begin{tabular}{lccccccc}
\\toprule
\\textbf{Model} & \\textbf{Clean} & \\textbf{Narrow} & \\textbf{Squashed} & \\textbf{Rot $\\pm 45^\\circ$} & \\textbf{Thick} & \\textbf{Noise OOD} & \\textbf{b1/b2/b3/b4} \\\\
\\midrule
${domRows}
\\bottomrule
\\end{tabular}
\\end{table}

\\begin{figure}[h!]
\\centering
\\fbox{\\parbox{0.94\\linewidth}{\\centering\\small \\textbf{Figure 1 (Stand Asset: \\texttt{paper\\_rtest\\_preview.json}):} Eight strictly held-out $64\\times 64$ $R_{\\text{test}}$ samples across Blocks \\texttt{b1--b4} comparing predictions of all 7 models (e.g., \\texttt{b2-1-3} exposes the linear $W_{\\text{head}}$ ceiling fixed only in Stage B, while \\texttt{b3-ood-1} shows Full SGD leaking Class-10 OOD into digit 4 whereas Interactive 4+, CWSR, and +16 Growth preserve Class-10 rejection).}}
\\caption{Held-out $R_{\\text{test}}$ representative samples and 7-model classification contrast.}
\\end{figure}

\\begin{figure}[h!]
\\centering
\\fbox{\\parbox{0.94\\linewidth}{\\centering\\small \\textbf{Figure 2 (Stand SVG Plot):} Two-panel Pareto frontier: (Left) $R_{\\text{test}}$ vs.\\ $\\log_{10}(1+\\|\\Delta W\\|_0)$ contrasting Interactive 4+ ($68.8\\%$ at $117$ edits) against $+16$ Growth ($75.0\\%$ at $12{,}480$ edits) and SGD ($83.3\\%$ at $68{,}971$ edits); (Right) Blind OOD vs.\\ $R_{\\text{test}}$ showing CWSR ($85.7\\%$) and $+16$ Growth ($87.2\\%$) outperforming Full SGD ($81.6\\%$) in safety preservation.}}
\\caption{Parameter-efficiency Pareto curve and Blind OOD safety tradeoff.}
\\end{figure}

\\begin{figure}[h!]
\\centering
\\fbox{\\parbox{0.94\\linewidth}{\\centering\\small \\textbf{Figure 3 (Stand SVG Plot):} Per-block $R_{\\text{test}}$ trajectories (\\texttt{b1} crisp, \\texttt{b2} faint dash, \\texttt{b3} freehand, \\texttt{b4} bare angular) across Slots $1\\to 7$, pinpointing where faint-dash \\texttt{b2} ($50\\%$) and \\texttt{b4} ($69\\%$) hit the linear $W_{\\text{head}}$ ceiling prior to Stage B ($75\\%/85\\%$).}}
\\caption{Per-block $R_{\\text{test}}$ progression across all seven experimental interventions.}
\\end{figure}

\\section{Glass-Box Discovery to Asymmetric CWSR-QP \\& Stage C Plan}
Interactive synapse surgery acts as a diagnostic hypothesis generator (isolating $w_0[65]=-0.37$, $w_0[60]=-0.33$, $w_6[84]$, $w_7[61]$, and upstream $44\\times 44$ / stride-2 boundaries). Crucially, the $18.8\\text{ pp}$ selectivity gap between Interactive 4+ ($68.8\\%$ via selective preservation of Class-10 detectors $j_{15},j_{75},j_{87}$) and uniform-ridge Slot 5 CWSR ($50.0\\%$, isotropic $\\gamma I$) establishes a direct next-generation mathematical formulation—\\textbf{Asymmetric OOD-Constrained CWSR-QP}:
\\begin{equation}
\\min_{\\Delta W}\\; \\tfrac{1}{2}\\,\\|\\Delta W\\,\\Gamma_{\\text{OOD}}^{1/2}\\|_F^2 + \\mathcal{L}_{\\text{tail}}(W_0+\\Delta W) \\quad \\text{s.t.}\\quad \\Delta W\\,U_{\\text{prin}} = 0,\\;\\; \\text{sCVaR}_{\\text{Blind OOD}}(W_0+\\Delta W) \\le \\tau_{\\text{OOD}},
\\end{equation}
where diagonal preservation matrix $\\Gamma_{\\text{OOD}}$ penalizes perturbations to empirical Class-10 detector units while convex inequality constraints bound Blind-OOD and heavy-tail degradation. Establishing why zero-SGD head-only surgery plateaus at $68.8\\%$ while Stage B reaches $75.0\\%$ and $83.3\\%$ yields an exact structural boundary rather than an uncharacterized failure. Current Repair Set $R$ ($n=130$) reflects single-writer collection; Stage C validation combines programmatic multi-writer \\texttt{EMNIST/USPS} postal-grid scaling ($n=500$--$1{,}000$, $\\ge 3$ seeds) with $\\ge 5$--$10$ unseen human writers ($\\ge 300$ samples via the stand JSON suite and \\texttt{REPRODUCE.md}).

\\begin{thebibliography}{9}
\\bibitem{takehi2026sparks} R.~Takehi et al., \`\`Sparks of weight-space programming,'' \\emph{MIT CSAIL}, Nov. 2026.
\\bibitem{meng2022rome} K.~Meng et al., \`\`Locating and editing factual associations in GPT,'' \\emph{NeurIPS}, 2022.
\\bibitem{meng2023memit} K.~Meng et al., \`\`Mass-editing memory in a transformer,'' \\emph{ICLR}, 2023.
\\bibitem{zeng2019owm} G.~Zeng et al., \`\`Continual learning of context-dependent processing,'' \\emph{Nature Machine Intelligence}, 2019.
\\bibitem{turtsevych2026cwsr} A.~G. Turtsevych, \`\`Counterfactual Weight-Space Repair (CWSR),'' \\emph{UNSEEN ENGINE Preprint}, Nov. 2026.
\\bibitem{barabash1995reciprocal} R.~I. Barabash, S.~I. Sidorenko, A.~G. Turtsevich, \\emph{Phys. Status Solidi (a)}, 150(2):K7--K9, 1995.
\\bibitem{barabash1997diffuse} R.~I. Barabash, A.~D. Rud, S.~I. Sidorenko, A.~G. Turtsevich, K.~V. Chuistov, \\emph{Metallofiz. Noveishie Tekhnol.}, 1997.
\\end{thebibliography}
\\end{document}`;
  };

  const buildMarkdownSource = () => {
    const mdTable = slotRows
      .map(({ st, m }) => {
        const tag =
          st.id === bestWeightSpaceId
            ? ' [0-SGD Leader]'
            : st.id === bestOverallId
            ? ' [Overall Leader]'
            : '';
        const rt = m ? `${m.rTest.correct}/${m.rTest.n} (${(m.rTest.accuracy * 100).toFixed(1)}%)` : '—';
        const flips = st.id === 'baseline' || !m ? '—' : `+${m.rTest.flipsFixed ?? 0}/-${m.rTest.flipsBroken ?? 0}`;
        const mn = m ? `${(m.mnistTest.accuracy * 100).toFixed(2)}%` : '—';
        const bo = m ? `${(m.domainMetrics.blindOod * 100).toFixed(1)}%` : '—';
        const dw = m ? `${m.changedWeights}` : '—';
        const tm = m ? `${m.timeSec.toFixed(2)}s` : '—';
        return `| ${st.labels[locale]}${tag} | ${dw} | ${rt} | ${flips} | ${mn} | ${bo} | ${tm} |`;
      })
      .join('\n');

    return `# ${isRu ? 'Безградиентный ремонт пространства весов в свёрточном зрении: Интерактивная хирургия синапсов человек+LLM, замкнутая CWSR, структурный рост и полное дообучение SGD' : 'Zero-Gradient Weight-Space Repair in Convolutional Vision: Interactive Human–LLM Synapse Surgery, Closed-Form CWSR, Structural Growth, and Full SGD'}

**Author:** Andrew Turtsevych (Andrii G. Turtsevych) · ORCID: 0009-0006-3537-2332  
**Affiliation:** UNSEEN ENGINE (NVIDIA Inception) × ATDIGIT Research Lab (\`unseenengine.tech\` · \`cwsr.unseenengine.tech\` · \`atdigit.tech\`)  
**Status:** Working Manuscript (${t.appVersion})  
**Dual Leaders:** Weight-Space Leader (0 SGD) = Slot 4 (${inter2M ? (inter2M.rTest.accuracy * 100).toFixed(1) : '68.8'}%, ${inter2M?.changedWeights ?? 117} edits) · Overall Block Leader = Slot 7 (${sgdM ? (sgdM.rTest.accuracy * 100).toFixed(1) : '83.3'}%, ${sgdM?.changedWeights ?? 68971} edits)

## Summary Table (Held-Out Repair Set R_test, n=48)
| Model | ΔW | R_test | Flips vs Base | MNIST 10k | Blind OOD | Time |
|---|---:|---:|---:|---:|---:|---:|
${mdTable}

## Emerging Priority: Asymmetric OOD-Constrained CWSR-QP (Eq. 2)
Motivated by the 18.8 pp selectivity gap between Slot 4+ (68.8%, protecting OOD units j15/j75/j87) and isotropic-ridge Slot 5 CWSR (50.0%, scalar γI):  
\`min_ΔW ½ || ΔW · Γ_OOD^(1/2) ||_F^2 + L_tail(W₀ + ΔW)\` s.t. \`ΔW · U_prin = 0\`, \`sCVaR_BlindOOD(W₀ + ΔW) <= τ_OOD\`.

## Stage C & Repository
See \`REPRODUCE.md\` and \`MODEL_CARD.md\` for full SHA-256 verification and Stage C validation (programmatic multi-writer \`EMNIST/USPS\` postal-grid scaling \`n = 500–1,000\` + unseen human writers \`n >= 300\`).
`;
  };

  const handleCopyLatex = async () => {
    await navigator.clipboard.writeText(buildLatexSource());
    setCopiedLatex(true);
    setTimeout(() => setCopiedLatex(false), 1800);
  };

  const handleCopyMarkdown = async () => {
    await navigator.clipboard.writeText(buildMarkdownSource());
    setCopiedMd(true);
    setTimeout(() => setCopiedMd(false), 1800);
  };

  const handleCopyPrompt = async () => {
    await navigator.clipboard.writeText(academicHandoffPrompt);
    setCopiedPrompt(true);
    setTimeout(() => setCopiedPrompt(false), 1800);
  };

  const txt = {
    badgeDraft: isRu
      ? 'РАБОЧИЙ ЧЕРНОВИК СТАТЬИ · СТИЛИСТИКА ZENODO / ARXIV · ЖИВЫЕ ДАННЫЕ СТЕНДА'
      : isUk
      ? 'РОБОЧА ЧЕРНЕТКА СТАТТІ · СТИЛІСТИКА ZENODO / ARXIV · ЖИВІ ДАНІ СТЕНДА'
      : 'WORKING MANUSCRIPT · ZENODO / ARXIV STYLE · LIVE STAND DATA',
    copyTex: isRu ? 'Копировать LaTeX (.tex)' : isUk ? 'Копіювати LaTeX (.tex)' : 'Copy LaTeX (.tex)',
    copyMd: isRu ? 'Копировать Markdown' : isUk ? 'Копіювати Markdown' : 'Copy Markdown',
    copyPrompt: isRu ? 'Копировать промпт академика' : isUk ? 'Копіювати промпт академіка' : 'Copy Academic Prompt',
    copied: isRu ? 'Скопировано' : isUk ? 'Скопійовано' : 'Copied',
    title: isRu
      ? 'Безградиентный ремонт пространства весов в свёрточном зрении: Интерактивная хирургия синапсов человек+LLM, замкнутая CWSR, структурный рост и полное дообучение SGD'
      : isUk
      ? 'Безградієнтний ремонт простору ваг у згортковому зорі: Інтерактивна хірургія синапсів людина+LLM, замкнута CWSR, структурний ріст та повне донавчання SGD'
      : 'Zero-Gradient Weight-Space Repair in Convolutional Vision: Interactive Human–LLM Synapse Surgery, Closed-Form CWSR, Structural Growth, and Full SGD',
    authorLine:
      'Andrew Turtsevych (Andrii G. Turtsevych) · Founder & CEO, UNSEEN ENGINE (NVIDIA Inception Program Member) · ATDIGIT Research Lab',
    dateLine: isRu
      ? 'Ноябрь 2026 · Рабочая редакция публикации (до внешней мульти-авторской валидации Этапа C)'
      : isUk
      ? 'Листопад 2026 · Робоча редакція публікації (до зовнішньої мульти-авторської валідації Етапу C)'
      : 'November 2026 · Live Manuscript Draft (Pending Stage C Multi-Writer Validation)',
  };

  const tocItems = isRu
    ? [
        { id: 'sec-abstract', label: 'Аннотация' },
        { id: 'sec-intro', label: '1. Введение' },
        { id: 'sec-related', label: '2. Новизна и связи' },
        { id: 'sec-arch', label: '3. Архитектура и R' },
        { id: 'sec-protocol', label: '4. Протокол и математика' },
        { id: 'sec-results', label: '5. Результаты и графики' },
        { id: 'sec-limits', label: '6. Дистилляция и Этап C' },
        { id: 'sec-repro', label: '7. SHA-256 и ссылки' },
        { id: 'sec-prompt', label: '8. Промпт для академика' },
      ]
    : isUk
    ? [
        { id: 'sec-abstract', label: 'Анотація' },
        { id: 'sec-intro', label: '1. Вступ' },
        { id: 'sec-related', label: '2. Новизна та зв’язки' },
        { id: 'sec-arch', label: '3. Архітектура та R' },
        { id: 'sec-protocol', label: '4. Протокол і математика' },
        { id: 'sec-results', label: '5. Результати й графіки' },
        { id: 'sec-limits', label: '6. Дистиляція й Етап C' },
        { id: 'sec-repro', label: '7. SHA-256 та джерела' },
        { id: 'sec-prompt', label: '8. Промпт для академіка' },
      ]
    : [
        { id: 'sec-abstract', label: 'Abstract' },
        { id: 'sec-intro', label: '1. Introduction' },
        { id: 'sec-related', label: '2. Novelty & Related' },
        { id: 'sec-arch', label: '3. Architecture & Set R' },
        { id: 'sec-protocol', label: '4. Protocol & Math' },
        { id: 'sec-results', label: '5. Results & Figures' },
        { id: 'sec-limits', label: '6. Distillation & Stage C' },
        { id: 'sec-repro', label: '7. SHA-256 & Refs' },
        { id: 'sec-prompt', label: '8. Academic Prompt' },
      ];

  const hasAll7 = slotRows.filter((r) => Boolean(r.m)).length;

  // Dynamic geometry points for Figure 2 (Pareto & OOD Tradeoff) and Figure 3 (Blocks b1–b4)
  const chartPoints = useMemo(() => {
    const shortNames: Record<string, string> = {
      baseline: '1.Base',
      exp_llm_direct: '2.H2',
      exp_llm_interactive: '3.Int1',
      exp_llm_interactive_plus: '4.Int2+',
      exp_cwsr: '5.CWSR',
      exp_growth: '6.+16',
      exp_sgd: '7.SGD',
    };
    return slotRows
      .filter((r) => Boolean(r.m))
      .map(({ st, m }) => {
        const mm = m!;
        return {
          id: st.id,
          short: shortNames[st.id] ?? st.id,
          dw: mm.changedWeights,
          logDw: Math.log10(1 + mm.changedWeights),
          rTest: mm.rTest.accuracy * 100,
          blindOod: mm.domainMetrics.blindOod * 100,
          b1: (mm.rTest.perBlock?.b1?.accuracy ?? 0) * 100,
          b2: (mm.rTest.perBlock?.b2?.accuracy ?? 0) * 100,
          b3: (mm.rTest.perBlock?.b3?.accuracy ?? 0) * 100,
          b4: (mm.rTest.perBlock?.b4?.accuracy ?? 0) * 100,
        };
      });
  }, [slotRows]);

  return (
    <div className="space-y-5 max-w-5xl mx-auto">
      {/* Sticky Manuscript Toolbar */}
      <div className="border-2 border-zinc-900 dark:border-zinc-500 bg-zinc-50 dark:bg-[#15171c] p-3.5 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2 min-w-0">
          <BookOpen className="w-4 h-4 text-[#F0402A] shrink-0" />
          <span className="text-xs font-mono-tabular font-semibold tracking-tight text-zinc-900 dark:text-zinc-100">
            {txt.badgeDraft} ({hasAll7}/{manifest.states.length} live)
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={handleCopyLatex}
            className="flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold border-2 border-zinc-900 dark:border-zinc-300 bg-white dark:bg-[#1d2027] hover:bg-zinc-900 hover:text-white dark:hover:bg-zinc-100 dark:hover:text-zinc-950 cursor-pointer transition-colors"
          >
            {copiedLatex ? <Check className="w-3.5 h-3.5 text-[#3dff8f]" /> : <Copy className="w-3.5 h-3.5" />}
            <span>{copiedLatex ? txt.copied : txt.copyTex}</span>
          </button>
          <button
            type="button"
            onClick={handleCopyMarkdown}
            className="flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold border border-zinc-400 dark:border-zinc-600 bg-white dark:bg-[#1d2027] hover:border-zinc-900 dark:hover:border-zinc-200 cursor-pointer transition-colors"
          >
            {copiedMd ? <Check className="w-3.5 h-3.5 text-[#3dff8f]" /> : <FileText className="w-3.5 h-3.5" />}
            <span>{copiedMd ? txt.copied : txt.copyMd}</span>
          </button>
          <a
            href="#sec-prompt"
            className="flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold border border-[#F0402A] text-[#F0402A] bg-white dark:bg-[#1d2027] hover:bg-[#F0402A] hover:text-white cursor-pointer transition-colors"
          >
            <Terminal className="w-3.5 h-3.5" />
            <span>{isRu ? 'Промпт академику ↓' : isUk ? 'Промпт академіку ↓' : 'Academic Prompt ↓'}</span>
          </a>
        </div>
      </div>

      {/* Quick TOC Jump Bar */}
      <nav className="border border-zinc-300 dark:border-zinc-700 bg-white dark:bg-[#17191e] px-3.5 py-2 flex flex-wrap items-center gap-x-4 gap-y-1.5 text-xs">
        {tocItems.map((item) => (
          <a
            key={item.id}
            href={`#${item.id}`}
            className="font-mono text-zinc-600 dark:text-zinc-300 hover:text-[#F0402A] underline underline-offset-4"
          >
            {item.label}
          </a>
        ))}
      </nav>

      {/* Main Academic Preprint Sheet (Zenodo / arXiv Styling) */}
      <article className="border-2 border-zinc-900 dark:border-zinc-500 bg-white dark:bg-[#17191e] px-6 py-8 sm:px-10 sm:py-10 space-y-8 leading-relaxed text-[14px] text-zinc-900 dark:text-zinc-100">
        {/* Title & Author Header */}
        <header className="text-center border-b-2 border-zinc-900 dark:border-zinc-600 pb-6 space-y-3">
          <div className="text-[11px] font-mono-tabular uppercase tracking-widest text-[#F0402A] font-semibold">
            UNSEEN ENGINE × ATDIGIT RESEARCH LAB · TECHNICAL PREPRINT ({t.appVersion})
          </div>
          <h1 className="text-xl sm:text-2xl font-bold tracking-tight leading-snug max-w-4xl mx-auto">
            {txt.title}
          </h1>
          <div className="text-sm font-semibold text-zinc-900 dark:text-zinc-100 pt-1">
            {txt.authorLine}
          </div>
          <div className="text-xs font-mono-tabular text-zinc-600 dark:text-zinc-400 flex flex-wrap items-center justify-center gap-x-2 gap-y-1">
            <span>
              ORCID:{' '}
              <a
                href="https://orcid.org/0009-0006-3537-2332"
                target="_blank"
                rel="noopener noreferrer"
                className="underline hover:text-[#F0402A]"
              >
                0009-0006-3537-2332
              </a>
            </span>
            <span>·</span>
            <a href="https://unseenengine.tech" target="_blank" rel="noopener noreferrer" className="underline hover:text-[#F0402A]">
              unseenengine.tech
            </a>
            <span>·</span>
            <a href="https://cwsr.unseenengine.tech" target="_blank" rel="noopener noreferrer" className="underline hover:text-[#F0402A]">
              cwsr.unseenengine.tech
            </a>
            <span>·</span>
            <a href="https://atdigit.tech" target="_blank" rel="noopener noreferrer" className="underline hover:text-[#F0402A]">
              atdigit.tech
            </a>
            <span>·</span>
            <span>andrew@unseenengine.tech</span>
          </div>
          <div className="text-xs italic text-zinc-500 dark:text-zinc-400">{txt.dateLine}</div>
        </header>

        {/* Abstract */}
        <section id="sec-abstract" className="border-2 border-zinc-900 dark:border-zinc-600 bg-zinc-50 dark:bg-[#1d2027] p-5 space-y-2">
          <h2 className="text-xs font-mono uppercase tracking-widest font-bold text-center">
            {isRu ? 'Аннотация (Abstract)' : isUk ? 'Анотація (Abstract)' : 'Abstract'}
          </h2>
          <p className="text-[13.5px] leading-relaxed text-zinc-800 dark:text-zinc-200">
            {isRu ? (
              <>
                Обученные свёрточные классификаторы демонстрируют высокую точность на номинальных тестовых данных, но резко деградируют при появлении структурированных сдвигов распределения, отсутствовавших при обучении. На 64×64 Depthwise-Separable CNN с <span className="font-mono-tabular">77 611</span> параметрами, достигающей <span className="font-mono-tabular font-semibold">{pct(baseM?.mnistTest.accuracy, 2)}</span> на чистом MNIST (<span className="font-mono-tabular">n = 10 000</span>) и <span className="font-mono-tabular font-semibold">{pct(baseM?.domainMetrics.blindOod, 1)}</span> отсева слепых не-цифр (Класс 10), предъявление одиночных рукописных цифр внутри пунктирных почтовых индексных рамок (выборка ремонта <span className="font-mono">R</span>, <span className="font-mono-tabular">n = 130</span>; <span className="font-mono">R_train = 82</span>, строго отложенный <span className="font-mono">R_test = 48</span>) обрушивает точность Базовой CNN до <span className="font-mono-tabular font-semibold text-[#F0402A]">{pct(baseM?.rTest.accuracy, 1)}</span> (<span className="font-mono-tabular">{baseM?.rTest.correct ?? 5}/{baseM?.rTest.n ?? 48}</span>). В рамках строго двухэтапного протокола с четырьмя анти-утечными барьерами мы сравниваем семь хронологических экспериментов (Слоты 1–7). <span className="font-semibold">Лидер пространства весов (0 SGD)</span> — Интерактивный Раунд 2+ (Слот 4) — поднимает <span className="font-mono">R_test</span> до <span className="font-mono-tabular font-semibold">{pct(inter2M?.rTest.accuracy, 1)}</span> (<span className="font-mono-tabular">+{inter2M?.rTest.flipsFixed ?? 28}/-0</span>, Макнемар <span className="font-mono-tabular">p = {fmtP(inter2M?.rTest.mcnemarP)}</span>) при точечной правке лишь <span className="font-mono-tabular">{inter2M?.changedWeights ?? 117}</span> весов (<span className="font-mono-tabular">0,15%</span> сети); замкнутая CWSR (Слот 5) даёт <span className="font-mono-tabular font-semibold">{pct(cwsrM?.rTest.accuracy, 1)}</span> за <span className="font-mono-tabular">52 мс</span> при сохранении <span className="font-mono-tabular font-semibold">{pct(cwsrM?.domainMetrics.blindOod, 1)}</span> слепого OOD. Этап B фиксирует <span className="font-semibold">Лидера общего блока</span> (полное дообучение SGD, Слот 7: <span className="font-mono-tabular font-semibold">{pct(sgdM?.rTest.accuracy, 1)}</span>, <span className="font-mono-tabular">{sgdM ? nf(sgdM.changedWeights, locale) : '68 971'}</span> весов) и структурный рост <span className="font-mono">+16</span> (Слот 6: <span className="font-mono-tabular">{pct(growthM?.rTest.accuracy, 1)}</span>, <span className="font-mono-tabular">{pct(growthM?.domainMetrics.blindOod, 1)}</span> OOD), точно разлагая вклад калибровки головы (<span className="font-mono-tabular">+58,4 п.п.</span>), расширения скрытого слоя (<span className="font-mono-tabular">+6,2 п.п.</span>) и разморозки свёрток (<span className="font-mono-tabular">+8,3 п.п.</span>) ценой деградации SGD на OOD (<span className="font-mono-tabular">{pct(sgdM?.domainMetrics.blindOod, 1)}</span>) и поворотах <span className="font-mono-tabular">±45°</span> (<span className="font-mono-tabular">{pct(sgdM?.domainMetrics.rot45, 1)}</span>).
              </>
            ) : isUk ? (
              <>
                На 64×64 Depthwise-Separable CNN (<span className="font-mono-tabular">77 611</span> ваг; <span className="font-mono-tabular">{pct(baseM?.mnistTest.accuracy, 2)}</span> MNIST, <span className="font-mono-tabular">{pct(baseM?.domainMetrics.blindOod, 1)}</span> OOD) цифри в пунктирних індексних рамках (Repair Set <span className="font-mono">R</span>, <span className="font-mono-tabular">82/48</span>) обвалюють Базу до <span className="font-mono-tabular">{pct(baseM?.rTest.accuracy, 1)}</span>. <span className="font-semibold">Лідер простору ваг (0 SGD)</span> — Інтерактив 4+ — дає <span className="font-mono-tabular font-semibold">{pct(inter2M?.rTest.accuracy, 1)}</span> (<span className="font-mono-tabular">117</span> синапсів), CWSR (5) — <span className="font-mono-tabular">{pct(cwsrM?.rTest.accuracy, 1)}</span> за <span className="font-mono-tabular">52 мс</span> із <span className="font-mono-tabular">{pct(cwsrM?.domainMetrics.blindOod, 1)}</span> OOD, а <span className="font-semibold">Загальний лідер</span> (SGD, Слот 7) бере <span className="font-mono-tabular">{pct(sgdM?.rTest.accuracy, 1)}</span> ціною <span className="font-mono-tabular">68 971</span> змінених ваг і просідання OOD до <span className="font-mono-tabular">{pct(sgdM?.domainMetrics.blindOod, 1)}</span>.
              </>
            ) : (
              <>
                Trained convolutional classifiers achieve high nominal test accuracy yet fail sharply under structured distribution shifts omitted during pre-training. On a 77,611-parameter 64×64 Depthwise-Separable CNN scoring <span className="font-mono-tabular">{pct(baseM?.mnistTest.accuracy, 2)}</span> on clean MNIST (<span className="font-mono-tabular">n = 10,000</span>) and <span className="font-mono-tabular">{pct(baseM?.domainMetrics.blindOod, 1)}</span> blind OOD rejection, presenting single digits inside dashed postal-index frames (Repair Set <span className="font-mono">R</span>, <span className="font-mono-tabular">82/48</span>) drops Base CNN accuracy to <span className="font-mono-tabular">{pct(baseM?.rTest.accuracy, 1)}</span>. Under our two-stage zero-leakage protocol, <span className="font-semibold">0-SGD Weight-Space Leader</span> Interactive Round 2+ (Slot 4) reaches <span className="font-mono-tabular font-semibold">{pct(inter2M?.rTest.accuracy, 1)}</span> (<span className="font-mono-tabular">+28/-0</span>, <span className="font-mono-tabular">p = {fmtP(inter2M?.rTest.mcnemarP)}</span>) editing just <span className="font-mono-tabular">{inter2M?.changedWeights ?? 117}</span> synapses, closed-form CWSR (Slot 5) attains <span className="font-mono-tabular">{pct(cwsrM?.rTest.accuracy, 1)}</span> in <span className="font-mono-tabular">52 ms</span> keeping <span className="font-mono-tabular">{pct(cwsrM?.domainMetrics.blindOod, 1)}</span> OOD, while Stage B identifies the <span className="font-semibold">Overall Leader</span> (Full SGD, <span className="font-mono-tabular">{pct(sgdM?.rTest.accuracy, 1)}</span>, <span className="font-mono-tabular">68,971</span> weights) and frozen-base <span className="font-mono">+16</span> Growth (<span className="font-mono-tabular">{pct(growthM?.rTest.accuracy, 1)}</span>, <span className="font-mono-tabular">{pct(growthM?.domainMetrics.blindOod, 1)}</span> OOD), decomposing linear-head bounds vs. backbone plasticity and SGD&apos;s OOD/rotation slippage.
              </>
            )}
          </p>
        </section>

        {/* Section 1: Introduction */}
        <section id="sec-intro" className="space-y-3">
          <h2 className="text-base font-bold border-b border-zinc-300 dark:border-zinc-700 pb-1">
            {isRu ? '1. Введение: Трилемма ремонта весов нейросети' : isUk ? '1. Вступ: Трилема ремонту ваг нейромережі' : '1. Introduction: The Weight-Space Repair Trilemma'}
          </h2>
          <p className="text-zinc-800 dark:text-zinc-200">
            {isRu
              ? 'В критически важных системах восприятия — от бортовых подсистем беспилотных автомобилей L4/L5 (Unseen Engine) до визуального контроля символов — обнаружение редкого или структурированного сбоя модели ставит перед инженером принципиальную проблему: как починить уже сертифицированную нейросеть по малой выборке контрпримеров (десятки образов), не переобучая её целиком с риском регрессий и потери калибровки? В данном исследовании мы переносим концепцию контрфактуального ремонта весов (CWSR) из задач замкнутого управления динамикой автомобиля [7] в область свёрточного компьютерного зрения и формулируем трилемму ремонта весов:'
              : 'In safety-critical perception—spanning L4/L5 autonomous driving stacks at Unseen Engine [7] and visual symbol recognition—exposing a systematic edge-case defect from dozens of real counterexamples creates a fundamental engineering trilemma:'}
          </p>
          <ol className="list-decimal pl-5 space-y-2 text-zinc-800 dark:text-zinc-200">
            <li>
              <span className="font-semibold">
                {isRu ? 'Стоимость и глобальное смещение при полном дообучении (SGD/Adam):' : 'Global Parameter Perturbation under Full SGD/Adam:'}
              </span>{' '}
              {isRu
                ? 'Классическое дообучение вынуждено менять десятки тысяч весов по всей глубине сети (включая свёрточные ядра Conv1–Conv3) на тысячах реплейных проходов, нарушая прежнюю сертификацию и вызывая перетряску уже верных номинальных предсказаний.'
                : 'Dense fine-tuning updates tens of thousands of weights across every convolutional and linear tensor over repeated epochs, invalidating prior domain certifications and churning nominal predictions.'}
            </li>
            <li>
              <span className="font-semibold">
                {isRu ? 'Конфликт между целевой точностью и удержанием OOD (Класс 10):' : 'Target Recovery vs. OOD Retention Interference:'}
              </span>{' '}
              {isRu
                ? 'Рукописные почтовые индексные цифры содержат пунктирную прямоугольную рамку вокруг штриха. Прямое подавление детекторов «Вне класса» (Класс 10) ради спасения цифр в рамке провоцирует утечку слепых каракулей и геометрических не-цифр в цифровые классы 0–9.'
                : 'Postal-index boxes resemble non-digit grid clutter; suppressing Class-10 weights to rescue boxed digits risks leaking blind scribbles into digit classes 0–9.'}
            </li>
            <li>
              <span className="font-semibold">
                {isRu ? 'Граница линейной разделимости над замороженным бэкбоном:' : 'Upstream Feature Separability Ceiling:'}
              </span>{' '}
              {isRu
                ? 'Любая хирургия только выходной линейной головы W_head (0 SGD) принципиально ограничена качеством представлений замороженных свёрток Conv1–Conv3 и скрытого слоя h ∈ ℝ⁹⁶. Сравнение безградиентных методов (Слоты 2–5) со структурным ростом (+16, Слот 6) и разморозкой свёрток (SGD, Слот 7) точно отделяет проблему калибровки чтения весов от дефицита свёрточных признаков.'
                : 'Zero-SGD surgery on W_head operates strictly within frozen h ∈ R^96 features; contrasting Stage A (Slots 2–5) against structural expansion (+16, Slot 6) and backbone fine-tuning (SGD, Slot 7) isolates readout miscalibration from feature-space bottlenecks.'}
            </li>
          </ol>
        </section>

        {/* Section 2: Related Work & Novelty */}
        <section id="sec-related" className="space-y-3">
          <h2 className="text-base font-bold border-b border-zinc-300 dark:border-zinc-700 pb-1">
            {isRu ? '2. Научная новизна, связь с Takehi et al. [1] и теория CWSR' : isUk ? '2. Наукова новизна, зв’язок із Takehi et al. [1] і теорія CWSR' : '2. Novelty vs. Takehi et al. [1] & Related Work'}
          </h2>
          <p className="text-zinc-800 dark:text-zinc-200">
            {isRu ? (
              <>
                <span className="font-semibold">Что нового мы вносим поверх Takehi et al. (MIT CSAIL, ноябрь 2026) [1].</span> В работе <em>«Sparks of weight-space programming»</em> [1] было впервые показано, что LLM могут напрямую читать и модифицировать весовые матрицы игрушечных 2-слойных MLP без обратного распространения. Наше исследование существенно расширяет и усложняет эту линию работ по четырём осям: (1) <span className="font-semibold">масштабирование на свёрточное зрение</span> (77 611-параметрическая 64×64 CNN с замороженными свёртками и нетривиальной геометро-пунктирной OOD-интерференцией); (2) <span className="font-semibold">введение 11-классового OOD-контракта</span>, где нельзя просто усилить нужные логиты — нужно удержать отсев слепых каракулей; (3) <span className="font-semibold">сравнение в едином протоколе</span> человеко-машинного интерактива с аналитической проекцией CWSR [7], ROME/MEMIT/OWM [2–4], ростом +16 и полным SGD; (4) <span className="font-semibold">построение модели «стеклянного ящика» для дистилляции в чистую математику</span>.
              </>
            ) : (
              <>
                <span className="font-semibold">Exact Novelty Beyond Takehi et al. (MIT CSAIL, Nov 2026) [1].</span> While Takehi et al. demonstrated LLM weight reading/writing on toy 2-layer MLPs, we advance the paradigm along four orthogonal axes: (1) scaling to a 77,611-param 64×64 Depthwise-Separable Vision CNN with frozen spatial features; (2) enforcing a live 11-class Blind-OOD rejection contract rather than closed-world accuracy alone; (3) benchmarking interactive human–LLM surgery head-to-head against closed-form null-space CWSR [7] (extending ROME/MEMIT/OWM [2–4]), frozen-base +16 prototype growth, and full Adam/SGD; and (4) demonstrating glass-box hypothesis discovery prior to pure-math distillation.
              </>
            )}
          </p>
          <p className="text-zinc-800 dark:text-zinc-200">
            {isRu ? (
              <>
                <span className="font-semibold">Физико-математическая преемственность (обратная локализация дефектов).</span> Идея выделять точечные сбои синаптической решётки по контрастам хвостовых активаций без разрушения номинальной ковариационной базы опирается на 1995–1997 гг. работы по реконструкции микродефектов и выделений фаз через форму узлов обратной решётки и диффузное рассеяние рентгеновских лучей в эвтектических композитах и монокристаллах жаропрочных сплавов [8, 9] (Барабаш, Сидоренко, Турцевич), а также на оптимизацию хвостовых рисков CVaR [5, 6].
              </>
            ) : (
              'Conceptually, isolating sparse synaptic faults from tail-activation contrasts without distorting nominal bulk covariance traces directly back to reciprocal-lattice point shape and diffuse X-ray scattering reconstruction of micro-defects in eutectic composites and single-crystal superalloys [8, 9] alongside tail-risk CVaR control [5, 6].'
            )}
          </p>
        </section>

        {/* Section 3: Architecture & Repair Set R */}
        <section id="sec-arch" className="space-y-3">
          <h2 className="text-base font-bold border-b border-zinc-300 dark:border-zinc-700 pb-1">
            {isRu ? '3. Архитектура 64×64 CNN, препроцессинг и выборка ремонта R' : isUk ? '3. Архітектура 64×64 CNN і вибірка ремонту R' : '3. Architecture, Preprocessing, and Repair Set R'}
          </h2>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-[13px]">
            <div className="border border-zinc-300 dark:border-zinc-700 p-4 space-y-2">
              <div className="font-mono text-xs font-semibold text-[#F0402A]">
                3.1 {isRu ? 'Почему выбрана 64×64 CNN-DS (77 611 весов)' : '64×64 Depthwise-Separable CNN (77,611 params)'}
              </div>
              <ul className="list-disc pl-4 space-y-1 text-zinc-700 dark:text-zinc-300">
                <li>
                  <span className="font-mono">Input 64×64×1 → Conv1(1→16, 3×3 s2, Pool2) → DW/PW2(16→32, Pool2) → DW/PW3(32→48, Pool4) → Flatten(768) → FC1(768→96, ReLU) → W_head(96→11)</span>.
                </li>
                <li>
                  {isRu
                    ? 'Вход 64×64 сохраняет разрывы пунктира почтового индекса, которые сливаются в 28×28. При этом масштабирование холста 280→44×44 превращает штрих кистью 3–4 px в субпиксельный след ~0,65–0,85 px.'
                    : '64×64 preserves dashed spacing lost at 28×28 while depthwise-separable blocks run client-side Float32 inference (~1.47M FLOPs/sample) and 96 ReLU units keep all 1,056 W_head synapses directly auditable.'}
                </li>
                <li>
                  {isRu
                    ? 'Базовая модель (Слот 1, seed = 42, Adam, 55k мульти-доменных цифр ±58° + 12k OOD-каракулей за эпоху) достигает 96,71% на MNIST 10k и 88,8% отсева слепого OOD.'
                    : 'Base CNN (seed=42, Adam, 55k multi-domain ±58° digits + 12k synthetic OOD/epoch) scores 96.71% on MNIST 10k and 88.8% on blind OOD.'}
                </li>
              </ul>
            </div>
            <div className="border border-zinc-300 dark:border-zinc-700 p-4 space-y-2">
              <div className="font-mono text-xs font-semibold text-[#F0402A]">
                3.2 {isRu ? 'Состав выборки R (n = 130 → 82 / 48)' : 'Adversarial Repair Set R (n = 130 → 82 / 48)'}
              </div>
              <ul className="list-disc pl-4 space-y-1 text-zinc-700 dark:text-zinc-300">
                <li>
                  <span className="font-mono font-semibold">Б1 (b1):</span>{' '}
                  {isRu ? 'Цифры 0–9 и OOD внутри чёткой 100% пунктирной рамки (по линейке).' : 'Digits 0–9 & OOD inside crisp 100%-ink dashed boxes.'}
                </li>
                <li>
                  <span className="font-mono font-semibold">Б2 (b2):</span>{' '}
                  {isRu ? 'Полупрозрачные (55%/25%) пунктирные рамки с другим шагом.' : 'Semi-transparent (55%/25%) variable-dash postal frames.'}
                </li>
                <li>
                  <span className="font-mono font-semibold">Б3 (b3):</span>{' '}
                  {isRu ? 'Пунктирные индексные рамки, нарисованные от руки без линейки.' : 'Freehand organic dashed frames.'}
                </li>
                <li>
                  <span className="font-mono font-semibold">Б4 (b4):</span>{' '}
                  {isRu ? '«Голые» угловатые индексные цифры без рамки (ломаная геометрия).' : 'Bare angular postal-geometry digits without dashed borders.'}
                </li>
                <li>
                  {isRu
                    ? 'Детерминированное разделение по хронологии сбора: варианты 1–2 каждого слота → R_train (n = 82); варианты 3+ → строго отложенный экзамен R_test (n = 48: Б1=11, Б2=12, Б3=12, Б4=13).'
                    : 'Deterministic chronological split: variants 1–2 → R_train (n = 82); variants 3+ → held-out R_test (n = 48: b1=11, b2=12, b3=12, b4=13).'}
                </li>
              </ul>
            </div>
          </div>
        </section>

        {/* Section 4: Zero-Leakage Protocol & Mathematical Formulation */}
        <section id="sec-protocol" className="space-y-3">
          <h2 className="text-base font-bold border-b border-zinc-300 dark:border-zinc-700 pb-1">
            {isRu ? '4. Четыре барьера чистоты и математическая формулировка' : isUk ? '4. Чотири бар’єри чистоти та математична формула' : '4. Four Anti-Leakage Barriers & Mathematical Formulation'}
          </h2>
          <p className="text-zinc-800 dark:text-zinc-200">
            {isRu
              ? 'Чтобы исключить подгонку гиперпараметров под отложенный тест и взаимные подсказки между методами, протокол стенда закрепляет 4 жёстких барьера: (1) ни один образец R_test (n = 48) никогда не передаётся ни в промпты LLM, ни в 2-фолд кросс-валидацию CWSR/+16/SGD; (2) Этап A (Слоты 2–5) выполняется строго при 0 эпохах SGD и 0 градиентных подсказок; (3) интерактивные Слоты 3 и 4 были полностью завершены и запечатаны по SHA-256 ДО первого запуска CWSR (Слот 5), чтобы закрытая форма CWSR не подсказывала человеку и LLM готовые координаты весов; (4) Этап B (Слоты 6 и 7) запускается только после фиксации всего Этапа A.'
              : 'Four protocol barriers isolate all methods: (1) R_test (n = 48) never enters prompts or CV; (2) Stage A (Slots 2–5) uses 0 SGD & 0 gradient hints; (3) Interactive Slots 3–4 were SHA-256 sealed before CWSR (Slot 5) ran; (4) Stage B (Slots 6–7) ran only after Stage A sealed.'}
          </p>
          <div className="border border-zinc-300 dark:border-zinc-700 bg-zinc-50 dark:bg-[#1d2027] p-4 font-mono text-xs space-y-2.5 overflow-x-auto">
            <div className="font-semibold text-zinc-900 dark:text-zinc-100">
              Eq. (1) — Closed-Form Null-Space CWSR Head Patch (Slot 5):
            </div>
            <div>
              Σ_nom = (1 / N_nom) · H_nom H_nom^T = U Λ U^T, &nbsp;&nbsp; P_⊥ = I − U_prin U_prin^T &nbsp;(r_prin = {tuning?.cwsr?.rPrin ?? 3}/96, ratio = {tuning?.cwsr?.ratio ?? 0.7})
            </div>
            <div>
              ΔW* = ΔU_tail · H_tail^T P_⊥ ( P_⊥ H_tail H_tail^T P_⊥ + γ I )⁻¹ P_⊥ &nbsp;(γ = {tuning?.cwsr?.gamma ?? 150}, boost = {tuning?.cwsr?.boost ?? 4})
            </div>
            <div className="pt-2 border-t border-zinc-200 dark:border-zinc-700 font-semibold text-[#F0402A]">
              Eq. (2) — {isRu ? 'Выведенный следующий метод (зафиксированный приоритет): Asymmetric OOD-Constrained CWSR-QP' : isUk ? 'Виведений наступний метод (пріоритет): Asymmetric OOD-Constrained CWSR-QP' : 'Derived Next-Generation Formulation (Proposed Priority): Asymmetric OOD-Constrained CWSR-QP'}
            </div>
            <div>
              min_ΔW &nbsp; ½ || ΔW · Γ_OOD^(1/2) ||_F^2 + L_tail(W₀ + ΔW) &nbsp;&nbsp; s.t. &nbsp; ΔW · U_prin = 0, &nbsp; sCVaR_OOD(W₀ + ΔW) ≤ τ_OOD
            </div>
            <div className="text-[11px] font-sans text-zinc-600 dark:text-zinc-400">
              {isRu
                ? 'Идея, рождённая прямо из разрыва 18,8 п.п. между Слотом 4+ (68,8%) и изотропной CWSR Слота 5 (50,0%): вместо скалярного штрафа γI вводится анизотропная матрица Γ_OOD, защищающая узкие детекторы Class-10 (j15, j75, j87), и явные выпуклые ограничения на отсев слепого OOD.'
                : 'Derived directly from the 18.8 pp selectivity gap between Slot 4+ (68.8%) and isotropic Slot 5 CWSR (50.0%): replaces scalar γI with per-neuron OOD preservation Γ_OOD protecting narrow Class-10 units (j15, j75, j87) under convex Blind-OOD / sCVaR bounds.'}
            </div>
          </div>
        </section>

        {/* Section 5: Live Quantitative Results & Visual Figures */}
        <section id="sec-results" className="space-y-5">
          <h2 className="text-base font-bold border-b border-zinc-300 dark:border-zinc-700 pb-1">
            {isRu ? '5. Количественные результаты, дуальные лидеры и графики (7 моделей)' : isUk ? '5. Кількісні результати, дуальні лідери та графіки (7 моделей)' : '5. Quantitative Results, Dual Leaders & Figures (7 Models)'}
          </h2>
          {loading ? (
            <div className="py-6 text-center text-xs font-mono text-zinc-500">
              {t.experiment.loadingResults}
            </div>
          ) : (
            <>
              {/* Dual Leader Highlights Banner */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div className="border-2 border-[#05080f] dark:border-zinc-400 bg-[#8fd8ff]/20 dark:bg-[#8fd8ff]/10 p-3.5 space-y-1">
                  <div className="flex items-center gap-2">
                    <span className="px-1.5 py-0.5 text-[10px] font-mono font-bold bg-[#8fd8ff] text-[#05080f] border border-[#05080f]">
                      {t.experiment.histWeightSpaceLeaderBadge}
                    </span>
                    <span className="text-xs font-bold">{t.experiment.histWeightSpaceLeaderFull}</span>
                  </div>
                  <div className="text-sm font-mono-tabular font-bold">
                    4. Interactive R2+: {pct(inter2M?.rTest.accuracy, 1)} ({inter2M?.rTest.correct ?? 33}/{inter2M?.rTest.n ?? 48}) · {inter2M?.changedWeights ?? 117} w · 0 SGD
                  </div>
                  <div className="text-[11px] text-zinc-600 dark:text-zinc-300">
                    {isRu
                      ? 'Лучший результат без градиентного обучения: +58,4 п.п. к Базе при изменении всего 0,15% весов.'
                      : 'Top zero-gradient result: +58.4 pp over Base by surgically editing only 0.15% of total network weights.'}
                  </div>
                </div>
                <div className="border-2 border-[#05080f] dark:border-zinc-400 bg-[#3dff8f]/20 dark:bg-[#3dff8f]/10 p-3.5 space-y-1">
                  <div className="flex items-center gap-2">
                    <span className="px-1.5 py-0.5 text-[10px] font-mono font-bold bg-[#3dff8f] text-[#05080f] border border-[#05080f]">
                      {t.experiment.histLeaderBadge}
                    </span>
                    <span className="text-xs font-bold">{t.experiment.histOverallLeaderFull}</span>
                  </div>
                  <div className="text-sm font-mono-tabular font-bold">
                    7. Full SGD: {pct(sgdM?.rTest.accuracy, 1)} ({sgdM?.rTest.correct ?? 40}/{sgdM?.rTest.n ?? 48}) · {sgdM ? nf(sgdM.changedWeights, locale) : '68 971'} w · 10 ep
                  </div>
                  <div className="text-[11px] text-zinc-600 dark:text-zinc-300">
                    {isRu
                      ? 'Потолок при полной разморозке Conv1–Conv3 (88,9% сети), но с просадкой Blind OOD до 81,6% и Rot ±45° до 87,1%.'
                      : 'Upper ceiling by unfreezing Conv1–Conv3 (88.9% of weights), trading Blind OOD down to 81.6% and Rot ±45° to 87.1%.'}
                  </div>
                </div>
              </div>

              {/* Table 1 */}
              <div className="space-y-1.5">
                <div className="text-xs font-semibold">
                  {isRu
                    ? 'Таблица 1. Сравнение всех 7 моделей на отложенном R_test (n = 48), MNIST 10k и слепом OOD (живые данные стенда).'
                    : 'Table 1. Complete 7-model benchmark on strictly held-out R_test (n = 48), MNIST 10k, Blind OOD (1k), and Cost.'}
                </div>
                <div className="overflow-x-auto border border-zinc-400 dark:border-zinc-600">
                  <table className="w-full text-[11.5px] border-collapse">
                    <thead>
                      <tr className="bg-zinc-100 dark:bg-[#1d2027] border-b border-zinc-400 dark:border-zinc-600 text-left">
                        <th className="py-2 px-2.5 font-semibold">{t.experiment.slotCol}</th>
                        <th className="py-2 px-2.5 font-semibold text-right">‖ΔW‖₀</th>
                        <th className="py-2 px-2.5 font-semibold text-right">R_train (82)</th>
                        <th className="py-2 px-2.5 font-semibold text-right">R_test (48)</th>
                        <th className="py-2 px-2.5 font-semibold text-right">Flips</th>
                        <th className="py-2 px-2.5 font-semibold text-right">McNemar p</th>
                        <th className="py-2 px-2.5 font-semibold text-right">MNIST 10k</th>
                        <th className="py-2 px-2.5 font-semibold text-right">Blind OOD</th>
                        <th className="py-2 px-2.5 font-semibold text-right">{t.experiment.timeCol}</th>
                        <th className="py-2 px-2.5 font-semibold text-right">SGD Compute</th>
                      </tr>
                    </thead>
                    <tbody>
                      {slotRows.map(({ st, m }) => {
                        const isOverall = st.id === bestOverallId;
                        const isWeightSpace = st.id === bestWeightSpaceId;
                        return (
                          <tr
                            key={st.id}
                            className={`border-b last:border-b-0 border-zinc-200 dark:border-zinc-700 ${
                              isOverall || isWeightSpace ? 'bg-zinc-50 dark:bg-[#1e232a]' : ''
                            }`}
                          >
                            <td className="py-2 px-2.5 font-medium whitespace-nowrap">
                              <div className="flex items-center gap-1.5">
                                <span>{st.labels[locale]}</span>
                                {isWeightSpace && (
                                  <span
                                    title={t.experiment.histWeightSpaceLeaderFull}
                                    className="px-1 py-0.5 text-[9.5px] font-mono font-bold bg-[#8fd8ff] text-[#05080f] leading-none"
                                  >
                                    {t.experiment.histWeightSpaceLeaderBadge}
                                  </span>
                                )}
                                {isOverall && (
                                  <span
                                    title={t.experiment.histOverallLeaderFull}
                                    className="px-1 py-0.5 text-[9.5px] font-mono font-bold bg-[#3dff8f] text-[#05080f] leading-none"
                                  >
                                    {t.experiment.histLeaderBadge}
                                  </span>
                                )}
                              </div>
                            </td>
                            <td className="py-2 px-2.5 font-mono-tabular text-right whitespace-nowrap">
                              {m ? nf(m.changedWeights, locale) : '—'}
                            </td>
                            <td className="py-2 px-2.5 font-mono-tabular text-right whitespace-nowrap">
                              {m ? `${m.rTrain.correct}/${m.rTrain.n} (${pct(m.rTrain.accuracy, 1)})` : '—'}
                            </td>
                            <td className="py-2 px-2.5 font-mono-tabular text-right font-bold text-[#F0402A] whitespace-nowrap">
                              {m ? `${m.rTest.correct}/${m.rTest.n} (${pct(m.rTest.accuracy, 1)})` : '—'}
                            </td>
                            <td className="py-2 px-2.5 font-mono-tabular text-right whitespace-nowrap">
                              {st.id === 'baseline' || !m
                                ? '—'
                                : `+${m.rTest.flipsFixed ?? 0}/-${m.rTest.flipsBroken ?? 0}`}
                            </td>
                            <td className="py-2 px-2.5 font-mono-tabular text-right whitespace-nowrap">
                              {st.id === 'baseline' || !m ? '—' : fmtP(m.rTest.mcnemarP)}
                            </td>
                            <td className="py-2 px-2.5 font-mono-tabular text-right whitespace-nowrap">
                              {m ? pct(m.mnistTest.accuracy, 2) : '—'}
                            </td>
                            <td className="py-2 px-2.5 font-mono-tabular text-right whitespace-nowrap">
                              {m ? pct(m.domainMetrics.blindOod, 1) : '—'}
                            </td>
                            <td className="py-2 px-2.5 font-mono-tabular text-right whitespace-nowrap">
                              {m ? `${nf(m.timeSec, locale, { maximumFractionDigits: 3 })} s` : '—'}
                            </td>
                            <td className="py-2 px-2.5 font-mono-tabular text-right whitespace-nowrap text-zinc-600 dark:text-zinc-300">
                              {st.id === 'baseline' || st.id === 'exp_growth' || st.id === 'exp_sgd'
                                ? fmtFlops(st.cost?.trainFlopsEstimate)
                                : '0 SGD'}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* FIGURE 1: 8 Real R_test 64x64 Visual Samples & Prediction Contrast */}
              <div className="border border-zinc-400 dark:border-zinc-600 p-4 space-y-3 bg-zinc-50/70 dark:bg-[#14161b]">
                <div className="space-y-0.5">
                  <div className="text-xs font-bold">
                    {isRu
                      ? 'Рисунок 1. Примеры отложенных тестовых образов R_test (реальный вход 64×64 CNN из Б1–Б4) и сравнение предсказаний всех ключевых моделей.'
                      : 'Figure 1. Representative held-out R_test inputs (actual 64×64 CNN tensors across b1–b4) and multi-model prediction contrast.'}
                  </div>
                  <p className="text-[11.5px] text-zinc-600 dark:text-zinc-400">
                    {isRu
                      ? 'Зелёный бейдж — верный ответ, красный — ошибка. Образ b2-1-3 наглядно иллюстрирует линейный барьер W_head (Этап A не решает бледную «1», но Этап B +16/SGD берёт уверенно), а b3-ood-1 показывает, как Полное SGD пропускает OOD в класс «4», тогда как Интерактив 4+, CWSR и Рост +16 сохраняют Класс 10.'
                      : 'Green badge = match true label; red = error. Note b2-1-3 exposing the linear W_head separability wall (fixed only once FC1 expands in +16/SGD), whereas b3-ood-1 shows Full SGD leaking Class-10 OOD into digit 4 while Interactive 4+, CWSR, and +16 Growth preserve OOD rejection.'}
                  </p>
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
                  {previewItems.map((item) => {
                    const trueStr = item.trueLabel === 10 ? 'OOD' : String(item.trueLabel);
                    const trackedModels = [
                      { key: 'baseline', label: 'Base' },
                      { key: 'exp_llm_direct', label: 'H2' },
                      { key: 'exp_llm_interactive_plus', label: 'Int4+' },
                      { key: 'exp_cwsr', label: 'CWSR' },
                      { key: 'exp_growth', label: '+16' },
                      { key: 'exp_sgd', label: 'SGD' },
                    ];
                    return (
                      <div
                        key={item.slotId}
                        className="border border-zinc-300 dark:border-zinc-700 bg-white dark:bg-[#1b1d23] p-2.5 flex items-start gap-2.5"
                      >
                        <div className="shrink-0 space-y-1 text-center">
                          {item.dataUrl ? (
                            <img
                              src={item.dataUrl}
                              alt={item.slotId}
                              width={64}
                              height={64}
                              className="w-16 h-16 border border-zinc-800 bg-black block"
                              style={{ imageRendering: 'pixelated' }}
                            />
                          ) : (
                            <div className="w-16 h-16 border border-zinc-800 bg-black" />
                          )}
                          <div className="text-[10px] font-mono font-bold text-zinc-700 dark:text-zinc-200">
                            {item.slotId}
                          </div>
                        </div>
                        <div className="min-w-0 flex-1 space-y-1.5">
                          <div className="text-[11px] font-mono-tabular font-bold border-b border-zinc-200 dark:border-zinc-700 pb-0.5">
                            True: <span className="text-[#F0402A]">{trueStr}</span>
                          </div>
                          <div className="grid grid-cols-2 gap-1">
                            {trackedModels.map((tm) => {
                              const pr = item.preds[tm.key];
                              const pVal = pr?.pred;
                              const ok = pVal === item.trueLabel;
                              const pStr = pVal === undefined ? '—' : pVal === 10 ? 'OOD' : String(pVal);
                              return (
                                <span
                                  key={tm.key}
                                  className={`px-1 py-0.5 text-[10px] font-mono-tabular border leading-tight flex items-center justify-between ${
                                    ok
                                      ? 'border-emerald-600/60 bg-emerald-500/15 text-emerald-800 dark:text-emerald-300'
                                      : 'border-rose-600/50 bg-rose-500/10 text-rose-700 dark:text-rose-300'
                                  }`}
                                >
                                  <span>{tm.label}:</span>
                                  <span className="font-bold">{pStr}</span>
                                </span>
                              );
                            })}
                          </div>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* FIGURE 2: 2-Panel SVG Pareto Frontier & OOD Tradeoff */}
              {chartPoints.length > 0 && (
                <div className="border border-zinc-400 dark:border-zinc-600 p-4 space-y-2.5 bg-zinc-50/70 dark:bg-[#14161b]">
                  <div className="text-xs font-bold">
                    {isRu
                      ? 'Рисунок 2. Двухпанельный Парето-фронт: точность R_test относительно числа изменённых весов (слева) и удержание слепого OOD против R_test (справа).'
                      : 'Figure 2. Two-panel Pareto Frontier: R_test vs. log10(1 + ||ΔW||_0) parameter edits (left) and Blind OOD retention vs. R_test (right).'}
                  </div>
                  <div className="overflow-x-auto">
                    <svg
                      viewBox="0 0 760 275"
                      className="w-full min-w-[640px] h-auto text-zinc-800 dark:text-zinc-200 font-mono"
                      role="img"
                      aria-label="Pareto and OOD tradeoff chart"
                    >
                      {/* Left Panel: R_test vs log10(1+dW) | x in [50..350], y in [30..220] */}
                      <text x="200" y="18" textAnchor="middle" fontSize="11" fontWeight="700" fill="currentColor">
                        {isRu ? 'R_test (%) vs log₁₀(1 + ‖ΔW‖₀)' : 'R_test (%) vs log10(1 + ||ΔW||_0)'}
                      </text>
                      {[0, 25, 50, 75, 100].map((v) => {
                        const y = 220 - (v / 100) * 190;
                        return (
                          <g key={`ly-${v}`}>
                            <line x1="50" y1={y} x2="350" y2={y} stroke="currentColor" strokeOpacity="0.16" strokeDasharray="3 3" />
                            <text x="44" y={y + 3} textAnchor="end" fontSize="9.5" fill="currentColor" opacity="0.75">
                              {v}%
                            </text>
                          </g>
                        );
                      })}
                      {[0, 1, 2, 3, 4, 5].map((lv) => {
                        const x = 50 + (lv / 5) * 300;
                        return (
                          <g key={`lx-${lv}`}>
                            <line x1={x} y1="30" x2={x} y2="220" stroke="currentColor" strokeOpacity="0.12" />
                            <text x={x} y="235" textAnchor="middle" fontSize="9.5" fill="currentColor" opacity="0.75">
                              10^{lv}
                            </text>
                          </g>
                        );
                      })}
                      <rect x="50" y="30" width="300" height="190" fill="none" stroke="currentColor" strokeWidth="1.2" />
                      {/* Connect Zero-SGD Frontier: Base -> CWSR -> H2 -> Int1 -> Int2+ */}
                      {(() => {
                        const orderA = ['baseline', 'exp_llm_direct', 'exp_llm_interactive', 'exp_llm_interactive_plus'];
                        const ptsA = orderA
                          .map((id) => chartPoints.find((p) => p.id === id))
                          .filter(Boolean) as typeof chartPoints;
                        if (ptsA.length < 2) return null;
                        const dStr = ptsA
                          .map((p, idx) => {
                            const x = 50 + (p.logDw / 5) * 300;
                            const y = 220 - (p.rTest / 100) * 190;
                            return `${idx === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
                          })
                          .join(' ');
                        return <path d={dStr} fill="none" stroke="#0284c7" strokeWidth="1.8" strokeDasharray="4 2" />;
                      })()}
                      {chartPoints.map((p) => {
                        const x = 50 + (p.logDw / 5) * 300;
                        const y = 220 - (p.rTest / 100) * 190;
                        const is0SgdLeader = p.id === 'exp_llm_interactive_plus';
                        const isOverall = p.id === 'exp_sgd';
                        const fill = isOverall ? '#3dff8f' : is0SgdLeader ? '#8fd8ff' : p.id === 'exp_cwsr' ? '#c3a6ff' : '#F0402A';
                        const dx = p.id === 'exp_sgd' ? -6 : p.id === 'exp_llm_interactive_plus' ? 8 : p.id === 'exp_llm_interactive' ? -6 : 6;
                        const dy = p.id === 'exp_llm_interactive_plus' ? -9 : p.id === 'exp_llm_interactive' ? 14 : p.id === 'exp_sgd' ? 14 : -7;
                        const anchor = p.id === 'exp_sgd' || p.id === 'exp_llm_interactive' ? 'end' : 'start';
                        return (
                          <g key={`lp-${p.id}`}>
                            <circle cx={x} cy={y} r={isOverall || is0SgdLeader ? 5.5 : 4} fill={fill} stroke="#05080f" strokeWidth="1.2" />
                            <text x={x + dx} y={y + dy} textAnchor={anchor} fontSize="9.5" fontWeight="700" fill="currentColor">
                              {p.short} ({p.rTest.toFixed(1)}%)
                            </text>
                          </g>
                        );
                      })}
                      <text x="200" y="255" textAnchor="middle" fontSize="9.5" fill="currentColor" opacity="0.75">
                        {isRu ? 'Масштаб правки log₁₀(1 + ‖ΔW‖₀) — левее экономнее' : 'Edit magnitude log10(1 + ||ΔW||_0) — leftward is sparser'}
                      </text>

                      {/* Right Panel: Blind OOD (%) vs R_test (%) | x in [430..735], y in [30..220] */}
                      <text x="582" y="18" textAnchor="middle" fontSize="11" fontWeight="700" fill="currentColor">
                        {isRu ? 'Слепой OOD (%) vs R_test (%)' : 'Blind OOD (%) vs R_test (%)'}
                      </text>
                      {/* Safe corner highlight */}
                      <rect x="560" y="30" width="175" height="65" fill="#3dff8f" fillOpacity="0.1" />
                      {[40, 60, 80, 100].map((v) => {
                        const y = 220 - ((v - 40) / 60) * 190;
                        return (
                          <g key={`ry-${v}`}>
                            <line x1="430" y1={y} x2="735" y2={y} stroke="currentColor" strokeOpacity="0.16" strokeDasharray="3 3" />
                            <text x="424" y={y + 3} textAnchor="end" fontSize="9.5" fill="currentColor" opacity="0.75">
                              {v}%
                            </text>
                          </g>
                        );
                      })}
                      {[0, 25, 50, 75, 100].map((v) => {
                        const x = 430 + (v / 100) * 305;
                        return (
                          <g key={`rx-${v}`}>
                            <line x1={x} y1="30" x2={x} y2="220" stroke="currentColor" strokeOpacity="0.12" />
                            <text x={x} y="235" textAnchor="middle" fontSize="9.5" fill="currentColor" opacity="0.75">
                              {v}%
                            </text>
                          </g>
                        );
                      })}
                      <rect x="430" y="30" width="305" height="190" fill="none" stroke="currentColor" strokeWidth="1.2" />
                      {chartPoints.map((p) => {
                        const x = 430 + (p.rTest / 100) * 305;
                        const y = 220 - (Math.max(40, Math.min(100, p.blindOod)) - 40) / 60 * 190;
                        const is0SgdLeader = p.id === 'exp_llm_interactive_plus';
                        const isOverall = p.id === 'exp_sgd';
                        const fill = isOverall ? '#3dff8f' : is0SgdLeader ? '#8fd8ff' : p.id === 'exp_cwsr' ? '#c3a6ff' : '#F0402A';
                        const dx = p.id === 'exp_growth' || p.id === 'exp_sgd' ? -7 : 7;
                        const dy = p.id === 'exp_sgd' ? 13 : p.id === 'exp_growth' ? -8 : p.id === 'exp_llm_direct' ? 13 : -6;
                        const anchor = p.id === 'exp_growth' || p.id === 'exp_sgd' ? 'end' : 'start';
                        return (
                          <g key={`rp-${p.id}`}>
                            <circle cx={x} cy={y} r={isOverall || is0SgdLeader ? 5.5 : 4} fill={fill} stroke="#05080f" strokeWidth="1.2" />
                            <text x={x + dx} y={y + dy} textAnchor={anchor} fontSize="9.5" fontWeight="700" fill="currentColor">
                              {p.short} ({p.blindOod.toFixed(0)}%)
                            </text>
                          </g>
                        );
                      })}
                      <text x="582" y="255" textAnchor="middle" fontSize="9.5" fill="currentColor" opacity="0.75">
                        {isRu ? 'Точность R_test (%) — правый верхний угол оптимум OOD + R_test' : 'R_test (%) — top-right corner is joint R_test + Blind OOD optimum'}
                      </text>
                    </svg>
                  </div>
                </div>
              )}

              {/* FIGURE 3: Per-Block b1–b4 SVG Trajectory Across Slots 1 -> 7 */}
              {chartPoints.length > 0 && (
                <div className="border border-zinc-400 dark:border-zinc-600 p-4 space-y-2.5 bg-zinc-50/70 dark:bg-[#14161b]">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="text-xs font-bold">
                      {isRu
                        ? 'Рисунок 3. Траектория точности по подблокам Б1–Б4 на отложенном R_test (n = 48) across Слотов 1 → 7.'
                        : 'Figure 3. Per-block R_test accuracy trajectories (b1–b4) across chronological Slots 1 → 7.'}
                    </div>
                    <div className="flex flex-wrap items-center gap-3 text-[10.5px] font-mono">
                      <span className="inline-flex items-center gap-1"><span className="w-3 h-1 bg-[#10b981] inline-block" /> b1 (crisp)</span>
                      <span className="inline-flex items-center gap-1"><span className="w-3 h-1 bg-[#0284c7] inline-block" /> b2 (faint)</span>
                      <span className="inline-flex items-center gap-1"><span className="w-3 h-1 bg-[#9333ea] inline-block" /> b3 (freehand)</span>
                      <span className="inline-flex items-center gap-1"><span className="w-3 h-1 bg-[#F0402A] inline-block" /> b4 (bare angular)</span>
                    </div>
                  </div>
                  <div className="overflow-x-auto">
                    <svg
                      viewBox="0 0 760 230"
                      className="w-full min-w-[600px] h-auto text-zinc-800 dark:text-zinc-200 font-mono"
                      role="img"
                      aria-label="Per-block R_test accuracy trajectory"
                    >
                      {[0, 25, 50, 75, 100].map((v) => {
                        const y = 185 - (v / 100) * 155;
                        return (
                          <g key={`b3y-${v}`}>
                            <line x1="55" y1={y} x2="735" y2={y} stroke="currentColor" strokeOpacity="0.15" strokeDasharray="3 3" />
                            <text x="48" y={y + 3} textAnchor="end" fontSize="9.5" fill="currentColor" opacity="0.75">
                              {v}%
                            </text>
                          </g>
                        );
                      })}
                      {/* Stage A / Stage B divider */}
                      <line x1="538" y1="22" x2="538" y2="185" stroke="#F0402A" strokeOpacity="0.45" strokeDasharray="4 3" />
                      <text x="530" y="26" textAnchor="end" fontSize="9" fontWeight="700" fill="currentColor" opacity="0.7">
                        ← Stage A (0 SGD)
                      </text>
                      <text x="546" y="26" textAnchor="start" fontSize="9" fontWeight="700" fill="#F0402A">
                        Stage B (Gradient) →
                      </text>
                      <rect x="55" y="30" width="680" height="155" fill="none" stroke="currentColor" strokeWidth="1.2" />

                      {(
                        [
                          { key: 'b1', color: '#10b981' },
                          { key: 'b2', color: '#0284c7' },
                          { key: 'b3', color: '#9333ea' },
                          { key: 'b4', color: '#F0402A' },
                        ] as const
                      ).map((series) => {
                        const dStr = chartPoints
                          .map((p, idx) => {
                            const x = 85 + (idx / Math.max(1, chartPoints.length - 1)) * 620;
                            const val = p[series.key];
                            const y = 185 - (val / 100) * 155;
                            return `${idx === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
                          })
                          .join(' ');
                        return (
                          <g key={series.key}>
                            <path d={dStr} fill="none" stroke={series.color} strokeWidth="2.1" />
                            {chartPoints.map((p, idx) => {
                              const x = 85 + (idx / Math.max(1, chartPoints.length - 1)) * 620;
                              const val = p[series.key];
                              const y = 185 - (val / 100) * 155;
                              return (
                                <circle
                                  key={`${series.key}-${p.id}`}
                                  cx={x}
                                  cy={y}
                                  r="3.2"
                                  fill={series.color}
                                  stroke="#05080f"
                                  strokeWidth="0.9"
                                />
                              );
                            })}
                          </g>
                        );
                      })}

                      {chartPoints.map((p, idx) => {
                        const x = 85 + (idx / Math.max(1, chartPoints.length - 1)) * 620;
                        return (
                          <text key={`b3x-${p.id}`} x={x} y="203" textAnchor="middle" fontSize="9.5" fontWeight="700" fill="currentColor">
                            {p.short}
                          </text>
                        );
                      })}
                    </svg>
                  </div>
                </div>
              )}

              {/* Table 2: Multi-domain & Block Breakdown */}
              <div className="space-y-1.5">
                <div className="text-xs font-semibold">
                  {isRu
                    ? 'Таблица 2. Удержание базовых геометрий (4×10k), отсев шумового OOD (1k) и разбивка R_test по блокам Б1–Б4.'
                    : 'Table 2. Geometric domain retention (4×10k), Noise OOD (1k), and per-block R_test accuracy (b1–b4).'}
                </div>
                <div className="overflow-x-auto border border-zinc-400 dark:border-zinc-600">
                  <table className="w-full text-[11.5px] border-collapse">
                    <thead>
                      <tr className="bg-zinc-100 dark:bg-[#1d2027] border-b border-zinc-400 dark:border-zinc-600 text-left">
                        <th className="py-2 px-2.5 font-semibold">{t.experiment.slotCol}</th>
                        <th className="py-2 px-2.5 font-semibold text-right">Narrow</th>
                        <th className="py-2 px-2.5 font-semibold text-right">Squashed</th>
                        <th className="py-2 px-2.5 font-semibold text-right">Rot ±45°</th>
                        <th className="py-2 px-2.5 font-semibold text-right">Thick</th>
                        <th className="py-2 px-2.5 font-semibold text-right">Noise OOD</th>
                        <th className="py-2 px-2.5 font-semibold text-right">{t.experiment.rBlocksCol}</th>
                      </tr>
                    </thead>
                    <tbody>
                      {slotRows.map(({ st, m }) => {
                        const b = m?.rTest.perBlock;
                        return (
                          <tr key={st.id} className="border-b last:border-b-0 border-zinc-200 dark:border-zinc-700">
                            <td className="py-2 px-2.5 font-medium whitespace-nowrap">{st.labels[locale]}</td>
                            <td className="py-2 px-2.5 font-mono-tabular text-right">{pct(m?.domainMetrics.narrow, 1)}</td>
                            <td className="py-2 px-2.5 font-mono-tabular text-right">{pct(m?.domainMetrics.squashed, 1)}</td>
                            <td className="py-2 px-2.5 font-mono-tabular text-right">{pct(m?.domainMetrics.rot45, 1)}</td>
                            <td className="py-2 px-2.5 font-mono-tabular text-right">{pct(m?.domainMetrics.thick, 1)}</td>
                            <td className="py-2 px-2.5 font-mono-tabular text-right">{pct(m?.domainMetrics.noiseOod, 1)}</td>
                            <td className="py-2 px-2.5 font-mono-tabular text-right whitespace-nowrap">
                              {b
                                ? `${pct(b.b1?.accuracy, 0)} / ${pct(b.b2?.accuracy, 0)} / ${pct(b.b3?.accuracy, 0)} / ${pct(b.b4?.accuracy, 0)}`
                                : '—'}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* Table 3: Mechanistic Discoveries in W_head */}
              <div className="space-y-1.5">
                <div className="text-xs font-semibold">
                  {isRu
                    ? 'Таблица 3. Ключевые механистические координаты W_head, вскрытые при интерактивной хирургии синапсов (Слоты 3–4, 0 SGD).'
                    : 'Table 3. Key mechanistic W_head synapse discoveries isolated during zero-SGD Interactive Surgery (Slots 3–4).'}
                </div>
                <div className="overflow-x-auto border border-zinc-400 dark:border-zinc-600">
                  <table className="w-full text-[11.5px] border-collapse">
                    <thead>
                      <tr className="bg-zinc-100 dark:bg-[#1d2027] border-b border-zinc-400 dark:border-zinc-600 text-left">
                        <th className="py-2 px-2.5 font-semibold font-mono">Synapse</th>
                        <th className="py-2 px-2.5 font-semibold">{isRu ? 'Обнаруженный механизм сбоя и хирургическая правка' : 'Isolated Defect Mechanism & Patch'}</th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr className="border-b border-zinc-200 dark:border-zinc-700">
                        <td className="py-2 px-2.5 font-mono font-semibold whitespace-nowrap">w0[65], w0[60]</td>
                        <td className="py-2 px-2.5">
                          {isRu
                            ? 'В Слоте 2 отрицательные веса (-0,37 и -0,33) обрушивали жирный «0» внутри пунктирной рамки в пользу ложного класса 8; восстановление знака в Слоте 3 разблокировало распознавание «0» в Б1–Б3 (4/4 на R_test).'
                            : 'Negative weights (-0.37, -0.33) in Slot 2 suppressed boxed "0" in favor of false Class-8; restoring positive sign recovered 4/4 "0" on R_test.'}
                        </td>
                      </tr>
                      <tr className="border-b border-zinc-200 dark:border-zinc-700">
                        <td className="py-2 px-2.5 font-mono font-semibold whitespace-nowrap">w6[84], w6[65]</td>
                        <td className="py-2 px-2.5">
                          {isRu
                            ? 'Отрицательный вес w6[84] заставлял угловатую голую индексную «6» (Б4) падать в «5»; усиление w6[84] (+0,48) и w6[65] (+0,36) в Слоте 4+ подняло точность на «6» до 4/4 (100% на R_test).'
                            : 'Negative w6[84] routed bare angular postal "6" into "5"; boosting w6[84] (+0.48) and w6[65] (+0.36) in Slot 4+ lifted "6" on R_test to 4/4 (100%).'}
                        </td>
                      </tr>
                      <tr className="border-b border-zinc-200 dark:border-zinc-700">
                        <td className="py-2 px-2.5 font-mono font-semibold whitespace-nowrap">w0[62], w0[84]</td>
                        <td className="py-2 px-2.5">
                          {isRu
                            ? 'Чрезмерное усиление в Слоте 3 (+0,63 и +0,62) перехватывало замкнутую «6» и «2» в Класс 0; калибровка в Слоте 4+ устранила паразитное притяжение.'
                            : 'Over-boosted weights (+0.63, +0.62) in Slot 3 pulled angular "6" and dashed "2" into Class 0; calibrated suppression in Slot 4+ removed the attractor.'}
                        </td>
                      </tr>
                      <tr>
                        <td className="py-2 px-2.5 font-mono font-semibold whitespace-nowrap">w7[61], w10[15/75/87]</td>
                        <td className="py-2 px-2.5">
                          {isRu
                            ? 'Повышение w7[61] ломает отсев буквы «П» (OOD) в пользу «7»; точечная защита истинных OOD-детекторов j15/j75/j87 позволила Слоту 4+ одновременно поднять Слепой OOD с 57,7% до 65,8% и R_test до 68,8%.'
                            : 'Boosting w7[61] breaks letter-"Pi" OOD rejection into "7"; protecting pure OOD detectors j15/j75/j87 lifted Blind OOD from 57.7% to 65.8% alongside 68.8% R_test.'}
                        </td>
                      </tr>
                    </tbody>
                  </table>
                </div>
              </div>
            </>
          )}
        </section>

        {/* Section 6: Glass-Box Distillation, Negative Bounds & Stage C */}
        <section id="sec-limits" className="space-y-3">
          <h2 className="text-base font-bold border-b border-zinc-300 dark:border-zinc-700 pb-1">
            {isRu ? '6. Дистилляция в математику, научная ценность потолка и Этап C' : isUk ? '6. Дистиляція в математику, цінність межі та Етап C' : '6. Pure-Math Distillation, Ceiling Findings & Stage C'}
          </h2>
          <ul className="list-disc pl-5 space-y-2 text-zinc-800 dark:text-zinc-200">
            <li>
              <span className="font-semibold">
                {isRu ? 'От «стеклянного ящика» (LLM+Человек) к приоритету Asymmetric OOD-Constrained CWSR-QP:' : 'Glass-Box Discovery → Asymmetric OOD-Constrained CWSR-QP Priority:'}
              </span>{' '}
              {isRu
                ? 'Интерактивная хирургия с LLM работает как диагностический микроскоп, вскрывший конкретные сломанные цепи (w0[65], w6[84], w7[61]) и показавший, почему Слот 4+ (68,8%) опередил изотропную CWSR Слота 5 (50,0%) на 18,8 п.п.: скалярное γI в равной степени тормозит правку и полезных, и OOD-опасных нейронов. Этим препринтом мы фиксируем научный приоритет на следующем шаге дистилляции — Asymmetric OOD-Constrained CWSR-QP (Eq. 2): выпуклом квадратичном программировании в нуль-пространстве P_⊥ с анизотропной защитой Γ_OOD (для j15/j75/j87) и явными ограничениями-неравенствами на sCVaR и отсев слепого OOD для сертифицируемой L4/L5 робототехники.'
                : 'Human+LLM surgery acts as an R&D diagnostic microscope isolating causal circuits (w0[65], w6[84], w7[61]) and proving why Slot 4+ (68.8%) outscored isotropic-ridge Slot 5 CWSR (50.0%) by +18.8 pp: scalar γI over-damps safe edits and under-protects specific OOD units. We formally propose Asymmetric OOD-Constrained CWSR-QP (Eq. 2)—weighted Γ_OOD inside null-space P_⊥ with convex Blind-OOD and sCVaR inequality constraints—as the deterministic distillation roadmap for certified L4/L5 autonomy.'}
            </li>
            <li>
              <span className="font-semibold">
                {isRu ? 'Почему точный потолок 68,8% (и превосходство SGD 83,3%) — важный научный результат:' : 'Why Measuring the 68.8% Zero-SGD Ceiling Is Scientifically Valuable:'}
              </span>{' '}
              {isRu
                ? 'Даже без обгона полного SGD (83,3%), эксперимент впервые численно разделил ошибку провала Базы (10,4%) на три физически измеримые доли: +58,4 п.п. лечит безградиентная калибровка головы (Слот 4+, 117 весов); +6,2 п.п. требует добавление 16 ReLU-прототипов при замороженном бэкбоне (Слот 6, 75,0%, 87,2% OOD, 92,0% Rot ±45°); и лишь последние +8,3 п.п. упираются в перестройку свёрток Conv1–Conv3 ценой падения OOD и наклона ±45°.'
                : 'Even without surpassing dense SGD (83.3%), decomposing the exact failure gap proves +58.4 pp is purely linear-head calibration (Slot 4+, 117 weights), +6.2 pp stems from hidden ReLU capacity (+16 Growth, 75.0% alongside 87.2% OOD and 92.0% Rot ±45°), and only the remaining +8.3 pp requires backbone unfreezing (with measurable OOD/rotation cost).'}
            </li>
            <li>
              <span className="font-semibold">
                {isRu ? 'Предел разрешимости Conv1–Conv3 и субпиксельного 44×44 входа:' : 'Conv1–Conv3 & Sub-Pixel 44×44 Resolution Ceiling:'}
              </span>{' '}
              {isRu
                ? 'Прямые тесты подтвердили три структурных ограничения замороженного бэкбона: (а) при сжатии 280→44×44 тонкие 3–4px штрихи внутри яркой 100% пунктирной сетки сливаются в те же нейроны j65/j61, что и OOD-решётки; (б) неполная верхняя перекладина (TopBarOnly) активирует те же стержневые признаки j93/j62/j49, что и реальные «1/5/7»; (в) округление Math.round(31.5 - COM) перед stride-2 свёрткой Conv1 вызывает дребезг логитов на ±1px сдвиге.'
                : 'Frozen Conv1–Conv3 exposes three physical limits: (a) 280→44×44 downsampling merges 3–4px strokes inside bright 100% dashed grids into OOD lattices; (b) TopBarOnly strokes trigger core units j93/j62/j49; (c) integer Math.round COM shifts interact with stride-2 Conv1.'}
            </li>
            <li>
              <span className="font-semibold">
                {isRu ? 'Готовность к GitHub, воспроизводимости и масштабируемому Этапу C:' : 'GitHub Packaging, Reproducibility & Scalable Stage C Protocol:'}
              </span>{' '}
              {isRu
                ? 'С полным пакетом GitHub (REPRODUCE.md, MODEL_CARD.md, 7/7 весов с SHA-256, n = 130) работа готова как честный препринт Zenodo / arXiv (v1). Для журнальной подачи (TMLR, IEEE) Этап C сочетает два независимых пути валидации при замороженных весах: (1) программную генерацию мульти-авторских индексных сеток поверх EMNIST/USPS (n = 500–1 000, >= 3 сида) для исключения субъективности отрисовки и (2) сбор >= 300 свежих образцов от >= 5–10 новых авторов через JSON-оценщик стенда.'
                : 'Packaged with REPRODUCE.md, MODEL_CARD.md, and 7/7 SHA-256 weights, the repository is ready as a transparent single-writer (n = 130) Zenodo/arXiv v1 preprint. For top peer-reviewed venues (TMLR, IEEE), Stage C pairs programmatic multi-writer EMNIST/USPS postal-grid scaling (n = 500–1,000, >= 3 random seeds) with >= 5–10 unseen human writers (>= 300 samples via the JSON batch evaluator).'}
            </li>
          </ul>
        </section>

        {/* Section 7: Reproducibility & References */}
        <section id="sec-repro" className="space-y-4">
          <h2 className="text-base font-bold border-b border-zinc-300 dark:border-zinc-700 pb-1">
            {isRu ? '7. Реестр воспроизводимости (SHA-256) и список литературы' : isUk ? '7. Реєстр відтворюваності (SHA-256) і список літератури' : '7. Reproducibility Registry (SHA-256) & References'}
          </h2>
          <div className="overflow-x-auto border border-zinc-300 dark:border-zinc-700">
            <table className="w-full text-[11px] border-collapse">
              <thead>
                <tr className="bg-zinc-100 dark:bg-[#1d2027] border-b border-zinc-300 dark:border-zinc-700 text-left">
                  <th className="py-1.5 px-2.5 font-semibold">{t.experiment.slotCol}</th>
                  <th className="py-1.5 px-2.5 font-semibold">{t.model.fileCol}</th>
                  <th className="py-1.5 px-2.5 font-semibold">{t.model.shaCol}</th>
                </tr>
              </thead>
              <tbody>
                {manifest.states.map((st) => (
                  <tr key={st.id} className="border-b last:border-b-0 border-zinc-200 dark:border-zinc-800">
                    <td className="py-1.5 px-2.5 font-medium whitespace-nowrap">{st.labels[locale]}</td>
                    <td className="py-1.5 px-2.5 font-mono">{st.weightsFile ?? '—'}</td>
                    <td className="py-1.5 px-2.5 font-mono break-all text-zinc-600 dark:text-zinc-300">
                      {st.weightsSha256 ?? '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="space-y-1.5 text-[12px] text-zinc-700 dark:text-zinc-300 border-t border-zinc-200 dark:border-zinc-700 pt-3">
            <div className="font-semibold text-zinc-900 dark:text-zinc-100">
              {isRu ? 'Литература (References)' : 'References'}
            </div>
            <div>[1] R. Takehi, J. Teoh, A. Zhang, O. Khattab, &ldquo;Sparks of weight-space programming: LLMs can natively read &amp; write neural network weights,&rdquo; <em>MIT CSAIL</em>, Nov. 2026.</div>
            <div>[2] K. Meng, D. Bau, A. Andonian, Y. Belinkov, &ldquo;Locating and editing factual associations in GPT,&rdquo; <em>NeurIPS</em>, vol. 35, pp. 17359–17372, 2022.</div>
            <div>[3] K. Meng, A. S. Sharma, A. Andonian, Y. Belinkov, D. Bau, &ldquo;Mass-editing memory in a transformer,&rdquo; <em>ICLR</em>, 2023.</div>
            <div>[4] G. Zeng, Y. Chen, B. Cui, S. Yu, &ldquo;Continual learning of context-dependent processing in neural networks,&rdquo; <em>Nature Machine Intelligence</em>, vol. 1, pp. 364–372, 2019.</div>
            <div>[5] R. T. Rockafellar, S. Uryasev, &ldquo;Optimization of conditional value-at-risk,&rdquo; <em>Journal of Risk</em>, vol. 2(3), pp. 21–41, 2000.</div>
            <div>[6] Y. Chow, M. Ghavamzadeh, L. Janson, M. Pavone, &ldquo;Risk-constrained reinforcement learning with percentile risk criteria,&rdquo; <em>JMLR</em>, vol. 18(167), pp. 1–51, 2018.</div>
            <div>[7] A. G. Turtsevych, &ldquo;Counterfactual Weight-Space Repair (CWSR): Mitigating heavy-tail autonomous driving failures via null-space projected synapse surgery,&rdquo; <em>UNSEEN ENGINE Preprint</em>, Nov. 2026 (<a href="https://cwsr.unseenengine.tech" target="_blank" rel="noopener noreferrer" className="underline hover:text-[#F0402A] inline-flex items-center gap-0.5">cwsr.unseenengine.tech <ExternalLink className="w-2.5 h-2.5" /></a>).</div>
            <div>[8] R. I. Barabash, S. I. Sidorenko, A. G. Turtsevich, &ldquo;Reciprocal lattice point shape in eutectic composites with different strengthening fibres,&rdquo; <em>Physica Status Solidi (a)</em>, vol. 150(2), pp. K7–K9, 1995 (doi:10.1002/pssa.2211500222).</div>
            <div>[9] R. I. Barabash, A. D. Rud, S. I. Sidorenko, A. G. Turtsevich, K. V. Chuistov, &ldquo;Diffuse scattering of X rays on formation of γ&prime; phase particles in single crystals of nickel-based superalloys,&rdquo; <em>Metallofizika i Noveishie Tekhnologii</em>, 1997.</div>
          </div>
        </section>

        {/* Section 8: Academic Agent Handoff Prompt */}
        <section id="sec-prompt" className="border-2 border-zinc-900 dark:border-zinc-400 bg-zinc-50 dark:bg-[#14161b] p-5 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-300 dark:border-zinc-700 pb-2.5">
            <div className="flex items-center gap-2">
              <Terminal className="w-4 h-4 text-[#F0402A] shrink-0" />
              <h2 className="text-sm font-bold">
                {isRu
                  ? '8. Промпт и ТЗ для агента-академика (передача статьи на дошлифовку)'
                  : isUk
                  ? '8. Промпт і ТЗ для агента-академіка (передача статті на шліфування)'
                  : '8. Academic Agent Handoff Prompt (Manuscript Polish & Peer-Review Prep)'}
              </h2>
            </div>
            <button
              type="button"
              onClick={handleCopyPrompt}
              className="flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold border-2 border-zinc-900 dark:border-zinc-300 bg-white dark:bg-[#1d2027] hover:bg-zinc-900 hover:text-white dark:hover:bg-zinc-100 dark:hover:text-zinc-950 cursor-pointer transition-colors"
            >
              {copiedPrompt ? <Check className="w-3.5 h-3.5 text-[#3dff8f]" /> : <Copy className="w-3.5 h-3.5" />}
              <span>{copiedPrompt ? txt.copied : txt.copyPrompt}</span>
            </button>
          </div>
          <p className="text-xs text-zinc-600 dark:text-zinc-400">
            {isRu
              ? 'Готовое структурированное задание со всеми верифицированными метриками, дуальными лидерами и акцентами новизны для передачи научному ИИ-ассистенту (или LaTeX-соавтору) перед публикацией на Zenodo / arXiv.'
              : 'Ready-to-copy academic specification encoding all verified numbers, dual leaders, novelty contrasts vs. Takehi et al., and Stage C criteria for your manuscript-polishing AI agent.'}
          </p>
          <pre className="p-3.5 bg-white dark:bg-[#0e1014] border border-zinc-300 dark:border-zinc-700 text-[11.5px] font-mono leading-relaxed whitespace-pre-wrap break-words text-zinc-800 dark:text-zinc-200 max-h-[360px] overflow-y-auto">
            {academicHandoffPrompt}
          </pre>
        </section>
      </article>
    </div>
  );
};
