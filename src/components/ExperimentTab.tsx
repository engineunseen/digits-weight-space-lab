import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Upload } from 'lucide-react';
import {
  CnnWeightsPayload,
  DecodedCnnWeights,
  decodeCnnWeightsPayload,
  runCnnInference,
} from '../lib/cnn64';
import { upsample28To64 } from '../lib/preprocess64';
import {
  ExperimentResultsV3,
  Locale,
  ModelManifest,
} from '../types/manifest';
import { nf, TranslationDict } from '../i18n/translations';

interface ExperimentTabProps {
  t: TranslationDict;
  locale: Locale;
  manifest: ModelManifest;
  weightsCache: Record<string, DecodedCnnWeights>;
}

type SectionFilter = 'all' | 'repair_r' | 'reference' | 'ood';
type HistMode = 'overview' | 'breakdown' | 'blocks';

const EXPERIMENT_SLOT_ORDER = [
  'baseline',
  'exp_llm_direct',
  'exp_llm_interactive',
  'exp_llm_interactive_plus',
  'exp_cwsr',
  'exp_growth',
  'exp_sgd',
] as const;

interface ParsedCustomSample {
  input64x64: Float32Array;
  trueLabel: number;
}

export const ExperimentTab: React.FC<ExperimentTabProps> = ({
  t,
  locale,
  manifest,
  weightsCache,
}) => {
  const [results, setResults] = useState<ExperimentResultsV3 | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [sectionFilter, setSectionFilter] = useState<SectionFilter>('all');
  const [histMode, setHistMode] = useState<HistMode>('overview');

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [customSamples, setCustomSamples] = useState<ParsedCustomSample[] | null>(null);
  const [customFileName, setCustomFileName] = useState<string>('');
  const [customError, setCustomError] = useState<string | null>(null);
  const [batchRows, setBatchRows] = useState<
    Array<{
      stateId: string;
      label: string;
      correct: number;
      total: number;
      accuracy: number;
      fixedVsBase: number;
      brokenVsBase: number;
    }>
  >([]);

  useEffect(() => {
    let active = true;
    setLoading(true);
    fetch('/results.json', { cache: 'no-store' })
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (
          active &&
          data &&
          (data.schemaVersion === '3.0' ||
            data.schemaVersion === '3.1' ||
            data.schemaVersion === '3.2')
        ) {
          setResults(data as ExperimentResultsV3);
        } else if (active) {
          setResults(null);
        }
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
  }, []);

  const pct = (v: number, digits = 2) =>
    `${nf(v * 100, locale, {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    })}%`;

  const ciStr = (ci: [number, number]) =>
    `[${nf(ci[0] * 100, locale, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}%, ${nf(
      ci[1] * 100,
      locale,
      { minimumFractionDigits: 2, maximumFractionDigits: 2 }
    )}%]`;

  const formatPval = (p?: number) => {
    if (p === undefined) return '—';
    if (p < 1e-12) return '< 1e-12';
    return p < 0.001
      ? p.toExponential(2)
      : nf(p, locale, { minimumFractionDigits: 4, maximumFractionDigits: 4 });
  };

  const evaluateCustomSet = async (samples: ParsedCustomSample[]) => {
    const availableStates = manifest.states.filter((s) => s.available && s.weightsFile);
    const loaded: Record<string, DecodedCnnWeights> = { ...weightsCache };
    for (const st of availableStates) {
      if (!loaded[st.id] && st.weightsFile) {
        try {
          const resp = await fetch(st.weightsFile, { cache: 'no-store' });
          const text = await resp.text();
          if (resp.ok && !text.trimStart().startsWith('<')) {
            const payload: CnnWeightsPayload = JSON.parse(text);
            loaded[st.id] = decodeCnnWeightsPayload(payload);
          }
        } catch {
          // skip failed optional weights
        }
      }
    }

    const baseW = loaded['baseline'];
    const baseMask = samples.map((s) =>
      baseW ? (runCnnInference(s.input64x64, baseW).top1 === s.trueLabel ? 1 : 0) : 0
    );

    const rows = availableStates
      .filter((st) => Boolean(loaded[st.id]))
      .map((st) => {
        const w = loaded[st.id];
        let correct = 0;
        let fixedVsBase = 0;
        let brokenVsBase = 0;
        samples.forEach((s, idx) => {
          const pred = runCnnInference(s.input64x64, w).top1;
          const ok = pred === s.trueLabel ? 1 : 0;
          if (ok) correct++;
          if (st.id !== 'baseline' && baseW) {
            if (baseMask[idx] === 0 && ok === 1) fixedVsBase++;
            if (baseMask[idx] === 1 && ok === 0) brokenVsBase++;
          }
        });
        return {
          stateId: st.id,
          label: st.labels[locale],
          correct,
          total: samples.length,
          accuracy: correct / samples.length,
          fixedVsBase,
          brokenVsBase,
        };
      });

    setBatchRows(rows);
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setCustomError(null);
    setCustomFileName(file.name);
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const parsed = JSON.parse(String(reader.result));
        const rawList = Array.isArray(parsed)
          ? parsed
          : Array.isArray(parsed?.samples)
          ? parsed.samples
          : null;
        if (!rawList || rawList.length === 0) throw new Error('Empty');
        const normalized: ParsedCustomSample[] = rawList.map((item: any) => {
          const arr64 = item.input64x64;
          const arr28 = item.input28x28 ?? item.x;
          const label = item.trueLabel ?? item.y;
          if (typeof label !== 'number') throw new Error('Bad label');

          if (Array.isArray(arr64) && arr64.length === 4096) {
            const f32 = new Float32Array(4096);
            let maxVal = 0;
            for (let i = 0; i < 4096; i++) {
              f32[i] = Number(arr64[i]);
              if (f32[i] > maxVal) maxVal = f32[i];
            }
            if (maxVal > 1.01) {
              for (let i = 0; i < 4096; i++) f32[i] /= 255.0;
            }
            return { input64x64: f32, trueLabel: label };
          }

          if (Array.isArray(arr28) && arr28.length === 784) {
            const f28 = new Float32Array(784);
            let maxVal = 0;
            for (let i = 0; i < 784; i++) {
              f28[i] = Number(arr28[i]);
              if (f28[i] > maxVal) maxVal = f28[i];
            }
            if (maxVal > 1.01) {
              for (let i = 0; i < 784; i++) f28[i] /= 255.0;
            }
            return { input64x64: upsample28To64(f28), trueLabel: label };
          }

          throw new Error('Bad item');
        });
        setCustomSamples(normalized);
        evaluateCustomSet(normalized);
      } catch {
        setCustomSamples(null);
        setBatchRows([]);
        setCustomError(t.experiment.batchError);
      }
    };
    reader.readAsText(file);
  };

  // Base CNN domains (exclude rot90 which was cleared along with premature +90° models)
  const domainKeys = useMemo(() => {
    if (!results) return [];
    return Object.keys(results.referenceCurves).filter((k) => k !== 'rot90');
  }, [results]);

  const nativeRefOod = results?.a8Ood.detectors.find((d) => d.method.includes('Native Class-11'));
  const nativeNaiveOod = results?.a8Ood.detectors.find((d) => d.method.includes('Naive Control'));

  const visualRows = useMemo(() => {
    if (!results) return [];
    const n = results.naiveControlCurves;
    const r = results.referenceCurves;
    const lblNaive =
      locale === 'ru'
        ? 'Наивный контроль (v2)'
        : locale === 'uk'
        ? 'Наївний контроль (v2)'
        : 'Naive Control (v2)';
    const lblRef =
      locale === 'ru'
        ? '1. Базовая CNN (±58° + класс 10)'
        : locale === 'uk'
        ? '1. Базова CNN (±58° + клас 10)'
        : '1. Base CNN (±58° + Out)';
    return [
      {
        label: lblNaive,
        clean: n.clean?.accuracy ?? 0,
        narrow: n.narrow?.accuracy ?? 0,
        squashed: n.squashed?.accuracy ?? 0,
        rot45: n.rot45?.accuracy ?? 0,
        thick: n.thick?.accuracy ?? 0,
        blindOod: nativeNaiveOod?.top1Rejection?.blindScribble ?? null,
      },
      {
        label: lblRef,
        clean: r.clean?.accuracy ?? 0,
        narrow: r.narrow?.accuracy ?? 0,
        squashed: r.squashed?.accuracy ?? 0,
        rot45: r.rot45?.accuracy ?? 0,
        thick: r.thick?.accuracy ?? 0,
        blindOod: nativeRefOod?.top1Rejection?.blindScribble ?? null,
      },
    ];
  }, [results, nativeNaiveOod, nativeRefOod, locale]);

  const liveCount = useMemo(
    () => manifest.states.filter((s) => s.available).length,
    [manifest.states]
  );

  const filterOptions: Array<{ id: SectionFilter; label: string }> = [
    { id: 'all', label: t.experiment.filterAll },
    { id: 'repair_r', label: t.experiment.filterRepairR },
    { id: 'reference', label: t.experiment.filterRef },
    { id: 'ood', label: t.experiment.filterOod },
  ];

  const classLabelFor = (cls?: string) => {
    switch (cls) {
      case 'reference':
        return t.experiment.classFilterRef;
      case 'classic':
        return t.experiment.classFilterClassic;
      case 'cwsr':
        return t.experiment.classFilterCwsr;
      case 'interactive':
        return t.experiment.classFilterInteractive;
      case 'expert':
        return t.experiment.classFilterExpert;
      case 'expand_ood':
        return t.experiment.classFilterExpandOod;
      default:
        return '—';
    }
  };

  return (
    <div className="space-y-6">
      <div className="border-b-2 border-zinc-900 dark:border-zinc-500 pb-3 flex flex-wrap items-baseline justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold tracking-tight">{t.experiment.title}</h2>
          <p className="text-xs text-zinc-500 dark:text-zinc-400 mt-1">{t.experiment.subtitle}</p>
        </div>
      </div>

      {/* Interactive Filter Tabs */}
      <div className="flex flex-wrap items-center border border-zinc-900 dark:border-zinc-500 bg-white dark:bg-[#17191e]">
        {filterOptions.map((opt) => {
          const isSelected = sectionFilter === opt.id;
          return (
            <button
              key={opt.id}
              type="button"
              onClick={() => setSectionFilter(opt.id)}
              className={`px-3 py-2 text-xs font-medium border-r last:border-r-0 border-zinc-300 dark:border-zinc-600 cursor-pointer whitespace-nowrap shrink-0 transition-colors ${
                isSelected
                  ? 'bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-950 font-semibold'
                  : 'text-zinc-700 dark:text-zinc-300 hover:bg-zinc-100 dark:hover:bg-zinc-800/60'
              }`}
            >
              {opt.label}
            </button>
          );
        })}
      </div>

      {loading || !results ? (
        <div className="border-2 border-zinc-900 dark:border-zinc-500 bg-white dark:bg-[#17191e] p-8 text-center text-xs font-mono">
          {t.experiment.loadingResults}
        </div>
      ) : (
        <>
          {/* Executive Summary + Visual Bar Grid */}
          <section className="border-2 border-zinc-900 dark:border-zinc-500 bg-white dark:bg-[#17191e] p-5 space-y-5">
            <div className="space-y-1 border-b border-zinc-200 dark:border-zinc-700 pb-3">
              <div className="text-xs font-semibold text-[#F0402A]">
                {t.experiment.goalLabel}
              </div>
              <p className="text-sm leading-snug text-zinc-900 dark:text-zinc-100">
                {t.experiment.goalText}
              </p>
            </div>

            {/* 4 Headline KPI Cards */}
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
              <div className="border border-zinc-300 dark:border-zinc-600 bg-zinc-50 dark:bg-[#1d2027] p-3.5 space-y-1">
                <div className="text-xs text-zinc-500 dark:text-zinc-400">
                  {t.experiment.kpiRefTitle}
                </div>
                <div className="text-xl font-bold font-mono-tabular">
                  {pct(results.referenceCurves.clean.accuracy)}
                </div>
                <div className="text-[11px] font-mono-tabular text-zinc-500 dark:text-zinc-400">
                  narrow {pct(results.referenceCurves.narrow.accuracy)} · rot45{' '}
                  {pct(results.referenceCurves.rot45.accuracy)}
                </div>
              </div>

              <div className="border border-zinc-300 dark:border-zinc-600 bg-zinc-50 dark:bg-[#1d2027] p-3.5 space-y-1">
                <div className="text-xs text-zinc-500 dark:text-zinc-400">
                  {t.experiment.kpiSquashShearTitle}
                </div>
                <div className="text-xl font-bold font-mono-tabular">
                  <span className="text-zinc-400 font-normal">
                    {pct(results.naiveControlCurves.squashed.accuracy, 1)} →{' '}
                  </span>
                  <span className="text-[#F0402A]">
                    {pct(results.referenceCurves.squashed.accuracy, 1)}
                  </span>
                </div>
                <div className="text-[11px] font-mono-tabular text-zinc-500 dark:text-zinc-400">
                  shear {pct(results.naiveControlCurves.shear.accuracy, 1)} →{' '}
                  {pct(results.referenceCurves.shear.accuracy, 1)}
                </div>
              </div>

              <div className="border border-zinc-300 dark:border-zinc-600 bg-zinc-50 dark:bg-[#1d2027] p-3.5 space-y-1">
                <div className="text-xs text-zinc-500 dark:text-zinc-400">
                  {t.experiment.kpiOodTitle}
                </div>
                <div className="text-xl font-bold font-mono-tabular text-[#F0402A]">
                  {nativeRefOod?.top1Rejection?.blindScribble !== undefined
                    ? pct(nativeRefOod.top1Rejection.blindScribble, 1)
                    : '—'}
                </div>
                <div className="text-[11px] font-mono-tabular text-zinc-500 dark:text-zinc-400">
                  AUROC{' '}
                  {nativeRefOod
                    ? nf(nativeRefOod.blindScribble.auroc, locale, {
                        minimumFractionDigits: 3,
                        maximumFractionDigits: 3,
                      })
                    : '—'}{' '}
                  (Naive{' '}
                  {nativeNaiveOod?.top1Rejection?.blindScribble !== undefined
                    ? pct(nativeNaiveOod.top1Rejection.blindScribble, 1)
                    : '—'}
                  )
                </div>
              </div>

              <div className="border border-zinc-300 dark:border-zinc-600 bg-zinc-50 dark:bg-[#1d2027] p-3.5 space-y-1">
                <div className="text-xs text-zinc-500 dark:text-zinc-400">
                  {t.experiment.kpiSeriesTitle}
                </div>
                <div className="text-xl font-bold font-mono-tabular">
                  {nf(liveCount, locale)} / {nf(manifest.states.length, locale)}
                </div>
                <div className="text-[11px] font-mono-tabular text-zinc-500 dark:text-zinc-400">
                  {t.experiment.kpiSeriesSub}
                </div>
              </div>
            </div>

            {/* Visual Outcome Summary Grid */}
            <div className="space-y-2.5 pt-1">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <h3 className="text-xs font-semibold">{t.experiment.visualTitle}</h3>
                <span className="text-[11px] text-zinc-500 dark:text-zinc-400">
                  {t.experiment.visualSubtitle}
                </span>
              </div>
              <div className="border border-zinc-300 dark:border-zinc-600 divide-y divide-zinc-200 dark:divide-zinc-700">
                {visualRows.map((row) => (
                  <div
                    key={row.label}
                    className="grid grid-cols-1 md:grid-cols-[220px_1fr] items-center gap-3 px-3 py-2 text-xs"
                  >
                    <div className="font-mono font-semibold">{row.label}</div>
                    <div className="grid grid-cols-2 sm:grid-cols-6 gap-3">
                      {(
                        [
                          { k: 'clean', val: row.clean, accent: false },
                          { k: 'narrow', val: row.narrow, accent: true },
                          { k: 'squash', val: row.squashed, accent: true },
                          { k: 'rot45', val: row.rot45, accent: true },
                          { k: 'thick', val: row.thick, accent: false },
                          { k: 'blindOOD', val: row.blindOod, accent: true },
                        ] as const
                      ).map((m) => (
                        <div key={m.k} className="space-y-1">
                          <div className="flex justify-between font-mono-tabular text-[11px]">
                            <span className="text-zinc-500 dark:text-zinc-400">{m.k}</span>
                            <span className="font-semibold">
                              {m.val !== null ? pct(m.val, 1) : '—'}
                            </span>
                          </div>
                          <div className="h-2 bg-zinc-100 dark:bg-[#121317] border border-zinc-300 dark:border-zinc-600">
                            {m.val !== null && (
                              <div
                                className={`h-full ${
                                  m.accent ? 'bg-[#F0402A]' : 'bg-zinc-900 dark:bg-zinc-200'
                                }`}
                                style={{ width: `${Math.max(1, m.val * 100)}%` }}
                              />
                            )}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </section>

          {/* SIGNATURE VERTICAL HISTOGRAM + SECTION 0: Repair Set R (1 → 2 → 3 → 4 → 5) */}
          {results.repairRChallenge &&
            (sectionFilter === 'all' || sectionFilter === 'repair_r') && (() => {
              const repairModels = results.repairRChallenge.models ?? {};
              const baseRTestAcc = repairModels.baseline?.rTest.accuracy ?? 0;
              const bestOverallId = EXPERIMENT_SLOT_ORDER.reduce<string | null>((bestId, mId) => {
                const candidate = repairModels[mId];
                if (!candidate) return bestId;
                if (!bestId) return mId;
                return candidate.rTest.accuracy > (repairModels[bestId]?.rTest.accuracy ?? -1)
                  ? mId
                  : bestId;
              }, null);

              const ZERO_SGD_SLOTS = new Set([
                'exp_llm_direct',
                'exp_llm_interactive',
                'exp_llm_interactive_plus',
                'exp_cwsr',
              ]);
              const bestWeightSpaceId = EXPERIMENT_SLOT_ORDER.reduce<string | null>((bestId, mId) => {
                if (!ZERO_SGD_SLOTS.has(mId)) return bestId;
                const candidate = repairModels[mId];
                if (!candidate) return bestId;
                if (!bestId) return mId;
                return candidate.rTest.accuracy > (repairModels[bestId]?.rTest.accuracy ?? -1)
                  ? mId
                  : bestId;
              }, null);

              const blockPrefix = locale === 'en' ? 'B' : 'Б';
              const histModes: Array<{ id: HistMode; label: string }> = [
                { id: 'overview', label: t.experiment.histModeOverview },
                { id: 'breakdown', label: t.experiment.histModeBreakdown },
                { id: 'blocks', label: t.experiment.histModeBlocks },
              ];

              return (
                <>
                  <section className="border-2 border-[#05080f] dark:border-zinc-400 bg-[#F4F3EF] dark:bg-[#17181b] text-[#05080f] dark:text-[#F1F0EB] overflow-hidden">
                    {/* Histogram Header Band */}
                    <div className="border-b-2 border-[#05080f] dark:border-zinc-500 px-5 py-4 flex flex-wrap items-start justify-between gap-4">
                      <div className="space-y-1 max-w-2xl">
                        <h3 className="text-base font-extrabold tracking-tight text-balance">
                          {t.experiment.histTitle}
                        </h3>
                        <p className="text-xs text-[#5b5a54] dark:text-[#9b9a93] leading-relaxed">
                          {t.experiment.histSubtitle}
                        </p>
                      </div>

                      {/* Mode Switcher */}
                      <div
                        className="inline-flex flex-wrap border border-[#05080f] dark:border-zinc-500 bg-white dark:bg-[#1e2025] divide-x divide-[#cfcdc4] dark:divide-[#34353a]"
                        role="tablist"
                        aria-label={t.experiment.histTitle}
                      >
                        {histModes.map((mode) => {
                          const active = histMode === mode.id;
                          return (
                            <button
                              key={mode.id}
                              type="button"
                              role="tab"
                              aria-selected={active}
                              onClick={() => setHistMode(mode.id)}
                              className={`px-3 py-2 text-xs font-semibold whitespace-nowrap shrink-0 cursor-pointer transition-colors ${
                                active
                                  ? 'bg-[#05080f] text-[#F4F3EF] dark:bg-[#F1F0EB] dark:text-[#05080f]'
                                  : 'text-[#5b5a54] dark:text-[#9b9a93] hover:bg-[#eceae3] dark:hover:bg-[#272930]'
                              }`}
                            >
                              {mode.label}
                            </button>
                          );
                        })}
                      </div>
                    </div>

                    {/* Legend Strip */}
                    <div className="border-b border-[#cfcdc4] dark:border-[#34353a] px-5 py-2.5 flex flex-wrap items-center justify-between gap-3 text-[11px] font-medium">
                      {histMode === 'overview' && (
                        <div className="flex flex-wrap items-center gap-x-5 gap-y-1.5">
                          <span className="inline-flex items-center gap-2 whitespace-nowrap">
                            <span className="w-3 h-3 bg-[#3dff8f] border border-[#05080f] inline-block shrink-0" />
                            <span>{t.experiment.histRTestLabel}</span>
                          </span>
                          <span className="inline-flex items-center gap-2 whitespace-nowrap">
                            <span className="w-3 h-3 bg-[#8fd8ff] border border-[#05080f] inline-block shrink-0" />
                            <span>{t.experiment.histMnistLabel}</span>
                          </span>
                          <span className="inline-flex items-center gap-2 whitespace-nowrap">
                            <span className="w-3 h-3 bg-[#c3a6ff] border border-[#05080f] inline-block shrink-0" />
                            <span>{t.experiment.histBlindOodLabel}</span>
                          </span>
                        </div>
                      )}
                      {histMode === 'breakdown' && (
                        <div className="flex flex-wrap items-center gap-x-5 gap-y-1.5">
                          <span className="inline-flex items-center gap-2 whitespace-nowrap">
                            <span className="w-3 h-3 bg-[#3dff8f] border border-[#05080f] inline-block shrink-0" />
                            <span>{t.experiment.histFixedLabel}</span>
                          </span>
                          <span className="inline-flex items-center gap-2 whitespace-nowrap">
                            <span className="w-3 h-3 bg-[#8fd8ff] border border-[#05080f] inline-block shrink-0" />
                            <span>{t.experiment.histKeptLabel}</span>
                          </span>
                          <span className="inline-flex items-center gap-2 whitespace-nowrap">
                            <span className="w-3 h-3 bg-[#e8210e] border border-[#05080f] inline-block shrink-0" />
                            <span>{t.experiment.histBrokenLabel}</span>
                          </span>
                          <span className="inline-flex items-center gap-2 whitespace-nowrap">
                            <span className="w-3 h-3 bg-[#05080f] dark:bg-zinc-600 border border-[#05080f] inline-block shrink-0" />
                            <span>{t.experiment.histErrorLabel}</span>
                          </span>
                        </div>
                      )}
                      {histMode === 'blocks' && (
                        <div className="flex flex-wrap items-center gap-x-5 gap-y-1.5">
                          <span className="inline-flex items-center gap-2 whitespace-nowrap">
                            <span className="w-3 h-3 bg-[#3dff8f] border border-[#05080f] inline-block shrink-0" />
                            <span>{blockPrefix}1</span>
                          </span>
                          <span className="inline-flex items-center gap-2 whitespace-nowrap">
                            <span className="w-3 h-3 bg-[#8fd8ff] border border-[#05080f] inline-block shrink-0" />
                            <span>{blockPrefix}2</span>
                          </span>
                          <span className="inline-flex items-center gap-2 whitespace-nowrap">
                            <span className="w-3 h-3 bg-[#c3a6ff] border border-[#05080f] inline-block shrink-0" />
                            <span>{blockPrefix}3</span>
                          </span>
                          <span className="inline-flex items-center gap-2 whitespace-nowrap">
                            <span className="w-3 h-3 bg-[#05080f] dark:bg-zinc-300 border border-[#05080f] inline-block shrink-0" />
                            <span>{blockPrefix}4</span>
                          </span>
                        </div>
                      )}
                      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[#5b5a54] dark:text-[#9b9a93] font-mono-tabular">
                        <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
                          <span className="px-1.5 py-0.5 bg-[#8fd8ff] text-[#05080f] font-bold text-[10px] leading-none border border-[#05080f]">
                            {t.experiment.histWeightSpaceLeaderBadge}
                          </span>
                          <span>{t.experiment.histWeightSpaceLeaderFull}</span>
                        </span>
                        <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
                          <span className="px-1.5 py-0.5 bg-[#3dff8f] text-[#05080f] font-bold text-[10px] leading-none border border-[#05080f]">
                            {t.experiment.histLeaderBadge}
                          </span>
                          <span>{t.experiment.histOverallLeaderFull}</span>
                        </span>
                        <span className="whitespace-nowrap">
                          n = {nf(results.repairRChallenge.split.rTestCount, locale)} R_test ·{' '}
                          {nf(10000, locale)} MNIST · {nf(1000, locale)} OOD
                        </span>
                      </div>
                    </div>

                    {/* 7-Column Vertical Bar Progression Grid (Strict Unified Horizontal Baseline) */}
                    <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-7 divide-y sm:divide-y-0 sm:divide-x divide-[#cfcdc4] dark:divide-[#34353a]">
                      {EXPERIMENT_SLOT_ORDER.map((mId) => {
                        const row = repairModels[mId];
                        const stateMeta = manifest.states.find((s) => s.id === mId);
                        const stateLabel = stateMeta?.labels[locale] ?? mId;
                        const isOverallLeader = Boolean(row && bestOverallId === mId);
                        const isWeightSpaceLeader = Boolean(row && bestWeightSpaceId === mId);
                        const isAnyLeader = isOverallLeader || isWeightSpaceLeader;
                        const ppUnit = locale === 'en' ? 'pp' : locale === 'uk' ? 'в.п.' : 'п.п.';

                        if (!row) {
                          const isInteractiveQueued =
                            mId === 'exp_llm_interactive' || mId === 'exp_llm_interactive_plus';
                          const isCwsrDeferred = mId === 'exp_cwsr';
                          const queuedBadge = isInteractiveQueued
                            ? t.experiment.histInteractiveQueuedBadge
                            : isCwsrDeferred
                            ? t.experiment.histCwsrQueuedBadge
                            : t.experiment.histQueuedBadge;
                          const queuedDesc = isInteractiveQueued
                            ? t.experiment.histInteractiveQueuedDesc
                            : isCwsrDeferred
                            ? t.experiment.histCwsrQueuedDesc
                            : t.experiment.histQueuedDesc;
                          const queuedNote = isInteractiveQueued
                            ? t.experiment.stageAInteractivePendingNote
                            : isCwsrDeferred
                            ? t.experiment.stageACwsrDeferredNote
                            : t.experiment.stageBPendingNote;

                          return (
                            <div
                              key={mId}
                              className={`p-2.5 flex flex-col ${
                                isInteractiveQueued
                                  ? 'bg-[#e9ebe5]/90 dark:bg-[#1c1f24]/90 text-[#3c3f3b] dark:text-[#b2b5ad]'
                                  : 'bg-[#eceae3]/70 dark:bg-[#1c1d22]/80 text-[#5b5a54] dark:text-[#9b9a93]'
                              }`}
                            >
                              {/* Locked 64px Header Band matching active columns */}
                              <div className="h-[64px] shrink-0 flex flex-col justify-start gap-1.5 overflow-hidden">
                                <div className="text-xs font-bold leading-snug line-clamp-2">
                                  {stateLabel}
                                </div>
                                <div className="text-[10.5px] font-mono-tabular truncate flex items-center gap-1.5">
                                  {isInteractiveQueued ? (
                                    <span className="px-1.5 py-0.5 bg-[#05080f] text-[#3dff8f] dark:bg-[#3dff8f] dark:text-[#05080f] font-bold leading-none">
                                      {queuedBadge}
                                    </span>
                                  ) : (
                                    <span>{queuedBadge}</span>
                                  )}
                                </div>
                              </div>

                              {/* Locked 208px Chart Frame matching active baseline */}
                              <div className="mt-3 relative h-52 shrink-0 border-b-2 border-[#b8b5ab] dark:border-[#3e4047] flex flex-col justify-end">
                                <div className="h-[85%] border border-dashed border-[#b8b5ab] dark:border-[#3e4047] bg-[#F4F3EF]/50 dark:bg-[#141519]/60 flex flex-col items-center justify-end p-2.5 relative">
                                  <div className="absolute inset-x-2.5 top-1/2 -translate-y-1/2 text-center space-y-1">
                                    <div className="text-xs font-semibold">
                                      {queuedDesc}
                                    </div>
                                    <div className="text-[10.5px] leading-snug opacity-85">
                                      {queuedNote}
                                    </div>
                                  </div>
                                  <div className="w-full grid grid-cols-3 gap-1.5 items-end h-14 opacity-35">
                                    <div className="h-5 border border-dashed border-[#8a877d] dark:border-zinc-600" />
                                    <div className="h-11 border border-dashed border-[#8a877d] dark:border-zinc-600" />
                                    <div className="h-9 border border-dashed border-[#8a877d] dark:border-zinc-600" />
                                  </div>
                                </div>
                              </div>

                              {/* Locked 16px Axis Sublabels Spacer */}
                              <div className="mt-2 mb-3 h-4 shrink-0 text-center text-[10px] font-mono opacity-60 leading-none flex items-center justify-center">
                                {histMode === 'overview' ? 'R_test · MNIST · OOD' : '—'}
                              </div>

                              {/* Locked Footer Band */}
                              <div className="border-t border-[#cfcdc4] dark:border-[#34353a] pt-3 space-y-1.5">
                                <div className="flex items-baseline justify-between gap-2">
                                  <span className="text-2xl font-extrabold font-mono-tabular tracking-tight py-0.5 leading-none">
                                    —
                                  </span>
                                  <span className="text-xs font-mono-tabular">R_test</span>
                                </div>
                                <div className="flex items-center justify-between text-[10.5px] font-mono-tabular">
                                  <span>{t.experiment.histMnistLabel}: —</span>
                                  <span>OOD: —</span>
                                </div>
                              </div>
                            </div>
                          );
                        }

                        const rTestPct = row.rTest.accuracy * 100;
                        const mnistPct = row.mnistTest.accuracy * 100;
                        const oodPct = row.domainMetrics.blindOod * 100;
                        const deltaPp = rTestPct - baseRTestAcc * 100;

                        const totalN = row.rTest.n || 48;
                        const fixedCnt = mId === 'baseline' ? 0 : (row.rTest.flipsFixed ?? 0);
                        const brokenCnt = mId === 'baseline' ? 0 : (row.rTest.flipsBroken ?? 0);
                        const keptCnt = Math.max(0, row.rTest.correct - fixedCnt);
                        const errCnt = Math.max(0, totalN - row.rTest.correct - brokenCnt);

                        const pb = row.rTest.perBlock;
                        const blockBars = [
                          {
                            code: `${blockPrefix}1`,
                            pct: (pb?.b1?.accuracy ?? 0) * 100,
                            color: 'bg-[#3dff8f]',
                          },
                          {
                            code: `${blockPrefix}2`,
                            pct: (pb?.b2?.accuracy ?? 0) * 100,
                            color: 'bg-[#8fd8ff]',
                          },
                          {
                            code: `${blockPrefix}3`,
                            pct: (pb?.b3?.accuracy ?? 0) * 100,
                            color: 'bg-[#c3a6ff]',
                          },
                          {
                            code: `${blockPrefix}4`,
                            pct: (pb?.b4?.accuracy ?? 0) * 100,
                            color: 'bg-[#05080f] dark:bg-zinc-200',
                          },
                        ];

                        return (
                          <div
                            key={mId}
                            className={`p-2.5 flex flex-col ${
                              isAnyLeader
                                ? 'bg-white dark:bg-[#1c1e24]'
                                : 'bg-[#F4F3EF] dark:bg-[#17181b]'
                            }`}
                          >
                            {/* Locked 64px Header Band across all 7 columns */}
                            <div className="h-[64px] shrink-0 flex flex-col justify-start gap-1.5 overflow-hidden">
                              <div className="text-[11.5px] font-extrabold leading-snug tracking-tight line-clamp-2">
                                {stateLabel}
                              </div>
                              <div className="flex items-center gap-x-1 text-[10px] font-mono-tabular text-[#5b5a54] dark:text-[#9b9a93] whitespace-nowrap overflow-hidden">
                                <span>
                                  {nf(row.changedWeights, locale)} {t.experiment.histModifiedLabel}
                                </span>
                                {isWeightSpaceLeader && (
                                  <>
                                    <span aria-hidden="true">·</span>
                                    <span
                                      title={t.experiment.histWeightSpaceLeaderFull}
                                      className="px-1 py-0.5 bg-[#8fd8ff] text-[#05080f] font-bold leading-none"
                                    >
                                      {t.experiment.histWeightSpaceLeaderBadge}
                                    </span>
                                  </>
                                )}
                                {isOverallLeader && (
                                  <>
                                    <span aria-hidden="true">·</span>
                                    <span
                                      title={t.experiment.histOverallLeaderFull}
                                      className="px-1 py-0.5 bg-[#3dff8f] text-[#05080f] font-bold leading-none"
                                    >
                                      {t.experiment.histLeaderBadge}
                                    </span>
                                  </>
                                )}
                              </div>
                            </div>

                            {/* Locked 208px Vertical Histogram Area (0%–100% aligns to top-[15%]..bottom-0 = 85% scale) */}
                            <div className="mt-3 relative h-52 shrink-0 border-b-2 border-[#05080f] dark:border-zinc-400">
                              {/* True-Scale Horizontal Gridlines: 100% at top-[15%], 75%, 50%, 25%, 0% at baseline */}
                              <div
                                className="absolute inset-x-0 top-[15%] bottom-0 pointer-events-none flex flex-col justify-between"
                                aria-hidden="true"
                              >
                                <div className="border-t border-dashed border-[#cfcdc4] dark:border-[#34353a] w-full" />
                                <div className="border-t border-dashed border-[#cfcdc4] dark:border-[#34353a] w-full" />
                                <div className="border-t border-dashed border-[#cfcdc4] dark:border-[#34353a] w-full" />
                                <div className="border-t border-dashed border-[#cfcdc4] dark:border-[#34353a] w-full" />
                                <div className="h-0" />
                              </div>

                              {histMode === 'overview' && (
                                <div className="relative z-10 h-full grid grid-cols-3 gap-1.5 px-0.5 items-end">
                                  {(
                                    [
                                      {
                                        key: 'R',
                                        val: rTestPct,
                                        digits: 1,
                                        barClass: 'bg-[#3dff8f]',
                                      },
                                      {
                                        key: 'M',
                                        val: mnistPct,
                                        digits: 1,
                                        barClass: 'bg-[#8fd8ff]',
                                      },
                                      {
                                        key: 'O',
                                        val: oodPct,
                                        digits: 1,
                                        barClass: 'bg-[#c3a6ff]',
                                      },
                                    ] as const
                                  ).map((item) => {
                                    const barPct = Math.max(3, Math.min(100, item.val));
                                    return (
                                      <div
                                        key={item.key}
                                        className="h-full flex flex-col justify-end items-center"
                                      >
                                        <span className="text-[9.5px] font-extrabold font-mono-tabular mb-1 whitespace-nowrap leading-none">
                                          {nf(item.val, locale, {
                                            minimumFractionDigits: item.digits,
                                            maximumFractionDigits: item.digits,
                                          })}
                                          %
                                        </span>
                                        <div
                                          className={`w-full border border-[#05080f] dark:border-zinc-900 ${item.barClass} transition-transform duration-150`}
                                          style={{ height: `${(barPct * 0.85).toFixed(2)}%` }}
                                        />
                                      </div>
                                    );
                                  })}
                                </div>
                              )}

                              {histMode === 'breakdown' && (
                                <div className="relative z-10 h-full flex flex-col items-center justify-end px-5">
                                  <div className="w-full h-[85%] border border-[#05080f] dark:border-zinc-400 flex flex-col-reverse overflow-hidden bg-[#dcdad2] dark:bg-[#2c2d31]">
                                    {(
                                      [
                                        {
                                          key: 'fixed',
                                          cnt: fixedCnt,
                                          cls: 'bg-[#3dff8f] text-[#05080f]',
                                        },
                                        {
                                          key: 'kept',
                                          cnt: keptCnt,
                                          cls: 'bg-[#8fd8ff] text-[#05080f]',
                                        },
                                        {
                                          key: 'broken',
                                          cnt: brokenCnt,
                                          cls: 'bg-[#e8210e] text-white',
                                        },
                                        {
                                          key: 'err',
                                          cnt: errCnt,
                                          cls: 'bg-[#05080f] dark:bg-zinc-600 text-[#F4F3EF]',
                                        },
                                      ] as const
                                    )
                                      .filter((seg) => seg.cnt > 0)
                                      .map((seg) => {
                                        const hPct = (seg.cnt / totalN) * 100;
                                        return (
                                          <div
                                            key={seg.key}
                                            className={`w-full flex items-center justify-center font-mono-tabular text-[11px] font-extrabold border-t first:border-t-0 border-[#05080f]/30 ${seg.cls}`}
                                            style={{ height: `${hPct}%` }}
                                            title={`${seg.cnt}/${totalN}`}
                                          >
                                            {hPct >= 7 ? nf(seg.cnt, locale) : ''}
                                          </div>
                                        );
                                      })}
                                  </div>
                                </div>
                              )}

                              {histMode === 'blocks' && (
                                <div className="relative z-10 h-full grid grid-cols-4 gap-1.5 px-0.5 items-end">
                                  {blockBars.map((blk) => {
                                    const barPct = Math.max(3, Math.min(100, blk.pct));
                                    return (
                                      <div
                                        key={blk.code}
                                        className="h-full flex flex-col justify-end items-center"
                                      >
                                        <span className="text-[10px] font-bold font-mono-tabular mb-1 whitespace-nowrap leading-none">
                                          {Math.round(blk.pct)}%
                                        </span>
                                        <div
                                          className={`w-full border border-[#05080f] dark:border-zinc-900 ${blk.color}`}
                                          style={{ height: `${(barPct * 0.85).toFixed(2)}%` }}
                                        />
                                      </div>
                                    );
                                  })}
                                </div>
                              )}
                            </div>

                            {/* Locked 16px Axis Sublabels under bar baseline */}
                            {histMode === 'overview' && (
                              <div className="mt-2 mb-3 h-4 shrink-0 grid grid-cols-3 gap-2 px-0.5 text-center text-[10px] font-mono font-semibold text-[#5b5a54] dark:text-[#9b9a93] items-center">
                                <span>R_test</span>
                                <span>MNIST</span>
                                <span>OOD</span>
                              </div>
                            )}
                            {histMode === 'breakdown' && (
                              <div className="mt-2 mb-3 h-4 shrink-0 text-center text-[10px] font-mono-tabular font-semibold text-[#5b5a54] dark:text-[#9b9a93] flex items-center justify-center">
                                +{nf(fixedCnt, locale)} / {nf(keptCnt, locale)} / -{nf(brokenCnt, locale)} / {nf(errCnt, locale)}
                              </div>
                            )}
                            {histMode === 'blocks' && (
                              <div className="mt-2 mb-3 h-4 shrink-0 grid grid-cols-4 gap-1.5 px-0.5 text-center text-[10px] font-mono font-semibold text-[#5b5a54] dark:text-[#9b9a93] items-center">
                                {blockBars.map((blk) => (
                                  <span key={blk.code}>{blk.code}</span>
                                ))}
                              </div>
                            )}

                            {/* Heavy Readout Footer */}
                            <div className="border-t border-[#cfcdc4] dark:border-[#34353a] pt-3 space-y-1.5">
                              <div className="flex items-baseline justify-between gap-1.5">
                                <span
                                  className={`text-xl font-extrabold font-mono-tabular tracking-tight leading-none ${
                                    isOverallLeader
                                      ? 'bg-[#3dff8f] text-[#05080f] px-1 py-0.5'
                                      : isWeightSpaceLeader
                                      ? 'bg-[#8fd8ff] text-[#05080f] px-1 py-0.5'
                                      : 'py-0.5'
                                  }`}
                                >
                                  {pct(row.rTest.accuracy, 1)}
                                </span>
                                <span className="text-[11px] font-mono-tabular font-semibold">
                                  {row.rTest.correct}/{row.rTest.n}
                                </span>
                              </div>

                              <div className="flex items-center justify-between text-[11px] font-mono-tabular text-[#5b5a54] dark:text-[#9b9a93]">
                                <span>
                                  {mId === 'baseline'
                                    ? '—'
                                    : `+${nf(deltaPp, locale, {
                                        minimumFractionDigits: 1,
                                        maximumFractionDigits: 1,
                                      })} ${ppUnit} ${t.experiment.histDeltaVsBase}`}
                                </span>
                                <span>
                                  {mId === 'baseline'
                                    ? 'p = —'
                                    : `p = ${formatPval(row.rTest.mcnemarP)}`}
                                </span>
                              </div>
                            </div>
                          </div>
                        );
                      })}
                    </div>

                    {/* 3-Column Symmetric Takeaway Strip */}
                    <div className="border-t-2 border-[#05080f] dark:border-zinc-500 grid grid-cols-1 md:grid-cols-3 divide-y md:divide-y-0 md:divide-x divide-[#cfcdc4] dark:divide-[#34353a] bg-white/70 dark:bg-[#1b1c21]">
                      <div className="p-4 space-y-1">
                        <div className="text-xs font-extrabold tracking-tight">
                          {t.experiment.histTakeawaySolvedLabel}
                        </div>
                        <p className="text-xs text-[#5b5a54] dark:text-[#9b9a93] leading-relaxed">
                          {t.experiment.histTakeawaySolvedBody}
                        </p>
                      </div>
                      <div className="p-4 space-y-1">
                        <div className="text-xs font-extrabold tracking-tight">
                          {t.experiment.histTakeawayMnistLabel}
                        </div>
                        <p className="text-xs text-[#5b5a54] dark:text-[#9b9a93] leading-relaxed">
                          {t.experiment.histTakeawayMnistBody}
                        </p>
                      </div>
                      <div className="p-4 space-y-1">
                        <div className="text-xs font-extrabold tracking-tight">
                          {t.experiment.histTakeawayTradeoffLabel}
                        </div>
                        <p className="text-xs text-[#5b5a54] dark:text-[#9b9a93] leading-relaxed">
                          {t.experiment.histTakeawayTradeoffBody}
                        </p>
                      </div>
                    </div>
                  </section>

                  <section className="border-2 border-zinc-900 dark:border-zinc-500 bg-white dark:bg-[#17191e] p-5 space-y-4">
                    <div>
                      <h3 className="text-sm font-semibold">{t.experiment.repairRTitle}</h3>
                      <p className="text-xs text-zinc-500 dark:text-zinc-400 mt-0.5">
                        {t.experiment.repairRSubtitle}
                      </p>
                    </div>
                    <div className="overflow-x-auto border border-zinc-300 dark:border-zinc-600">
                      <table className="w-full text-xs border-collapse">
                        <thead>
                          <tr className="bg-zinc-100 dark:bg-[#1d2027] border-b border-zinc-300 dark:border-zinc-600 text-left">
                            <th className="py-2 px-3 font-semibold">{t.experiment.slotCol}</th>
                            <th className="py-2 px-3 font-semibold text-right">
                              {t.experiment.rTestCol} (n={nf(results.repairRChallenge.split.rTestCount, locale)})
                            </th>
                            <th className="py-2 px-3 font-semibold text-right">{t.experiment.flipsCol}</th>
                            <th className="py-2 px-3 font-semibold text-right">{t.experiment.mcnemarCol}</th>
                            <th className="py-2 px-3 font-semibold text-right">{t.experiment.rBlocksCol}</th>
                            <th className="py-2 px-3 font-semibold text-right">
                              {t.experiment.rTrainCol} (n={nf(results.repairRChallenge.split.rTrainCount, locale)})
                            </th>
                            <th className="py-2 px-3 font-semibold text-right">{t.experiment.testAccCol}</th>
                            <th className="py-2 px-3 font-semibold text-right">{t.experiment.blindOodCol}</th>
                            <th className="py-2 px-3 font-semibold text-right">{t.experiment.changedWeightsCol}</th>
                            <th className="py-2 px-3 font-semibold text-right">{t.experiment.timeCol}</th>
                          </tr>
                        </thead>
                        <tbody>
                          {EXPERIMENT_SLOT_ORDER.map((mId) => {
                            const row = results.repairRChallenge?.models?.[mId];
                            const stateLabel =
                              manifest.states.find((s) => s.id === mId)?.labels[locale] ?? mId;
                        if (!row) {
                          const isInteractiveQueued =
                            mId === 'exp_llm_interactive' || mId === 'exp_llm_interactive_plus';
                          const isCwsrDeferred = mId === 'exp_cwsr';
                          return (
                            <tr
                              key={mId}
                              className="border-b last:border-b-0 border-zinc-200 dark:border-zinc-700 bg-zinc-50/60 dark:bg-[#14161b]"
                            >
                              <td className="py-2 px-3 font-medium text-zinc-500 dark:text-zinc-400 whitespace-nowrap">
                                {stateLabel}
                              </td>
                              <td
                                colSpan={9}
                                className="py-2 px-3 text-xs italic text-zinc-500 dark:text-zinc-400"
                              >
                                {isInteractiveQueued
                                  ? t.experiment.stageAInteractivePendingNote
                                  : isCwsrDeferred
                                  ? t.experiment.stageACwsrDeferredNote
                                  : t.experiment.stageBPendingNote}
                              </td>
                            </tr>
                          );
                        }
                        const pb = row.rTest.perBlock;
                        const blkStr = ['b1', 'b2', 'b3', 'b4']
                          .map((b) => (pb?.[b]?.n ? `${Math.round(pb[b].accuracy * 100)}%` : '—'))
                          .join(' / ');
                        const isOverallRow = bestOverallId === mId;
                        const isWeightSpaceRow = bestWeightSpaceId === mId;
                        return (
                          <tr
                            key={mId}
                            className={`border-b last:border-b-0 border-zinc-200 dark:border-zinc-700 ${
                              isOverallRow || isWeightSpaceRow ? 'bg-zinc-50 dark:bg-[#1e232a]' : ''
                            }`}
                          >
                            <td className="py-2 px-3 font-medium whitespace-nowrap">
                              <div className="flex items-center gap-2">
                                <span>{stateLabel}</span>
                                {isWeightSpaceRow && (
                                  <span
                                    title={t.experiment.histWeightSpaceLeaderFull}
                                    className="px-1.5 py-0.5 text-[10px] font-mono font-bold bg-[#8fd8ff] text-[#05080f] leading-none"
                                  >
                                    {t.experiment.histWeightSpaceLeaderBadge}
                                  </span>
                                )}
                                {isOverallRow && (
                                  <span
                                    title={t.experiment.histOverallLeaderFull}
                                    className="px-1.5 py-0.5 text-[10px] font-mono font-bold bg-[#3dff8f] text-[#05080f] leading-none"
                                  >
                                    {t.experiment.histLeaderBadge}
                                  </span>
                                )}
                              </div>
                            </td>
                            <td className="py-2 px-3 font-mono-tabular text-right font-semibold text-[#F0402A] whitespace-nowrap">
                              {pct(row.rTest.accuracy, 1)} ({row.rTest.correct}/{row.rTest.n})
                            </td>
                            <td className="py-2 px-3 font-mono-tabular text-right whitespace-nowrap">
                              {mId === 'baseline' ? (
                                '—'
                              ) : (
                                <>
                                  +{nf(row.rTest.flipsFixed ?? 0, locale)} /{' '}
                                  <span className="text-[#F0402A]">
                                    -{nf(row.rTest.flipsBroken ?? 0, locale)}
                                  </span>
                                </>
                              )}
                            </td>
                            <td className="py-2 px-3 font-mono-tabular text-right text-zinc-500 whitespace-nowrap">
                              {mId === 'baseline' ? '—' : formatPval(row.rTest.mcnemarP)}
                            </td>
                            <td className="py-2 px-3 font-mono-tabular text-right whitespace-nowrap">
                              {blkStr}
                            </td>
                            <td className="py-2 px-3 font-mono-tabular text-right text-zinc-500 dark:text-zinc-400 whitespace-nowrap">
                              {pct(row.rTrain.accuracy, 1)}
                            </td>
                            <td className="py-2 px-3 font-mono-tabular text-right font-semibold whitespace-nowrap">
                              {pct(row.mnistTest.accuracy, 2)}
                            </td>
                            <td className="py-2 px-3 font-mono-tabular text-right whitespace-nowrap">
                              {pct(row.domainMetrics.blindOod, 1)}
                            </td>
                            <td className="py-2 px-3 font-mono-tabular text-right whitespace-nowrap">
                              {nf(row.changedWeights, locale)}
                            </td>
                            <td className="py-2 px-3 font-mono-tabular text-right whitespace-nowrap">
                              {nf(row.timeSec, locale, { maximumFractionDigits: 2 })} s
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>

                {results.repairRChallenge.tuning?.llmDirect && (
                  <div className="border border-zinc-300 dark:border-zinc-600 bg-zinc-50 dark:bg-[#1d2027] p-3.5 space-y-2 text-xs">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="font-semibold font-mono">
                        {t.experiment.llmNotePrefix}: {results.repairRChallenge.tuning.llmDirect.modelUsed} ·{' '}
                        {nf(results.repairRChallenge.tuning.llmDirect.changedWeights, locale)} synapses ·{' '}
                        {nf(results.repairRChallenge.tuning.llmDirect.totalLatencyMs, locale)} ms
                      </div>
                      {results.repairRChallenge.tuning.llmDirect.gradientHintsUsed === false && (
                        <span className="px-2 py-0.5 text-[10px] font-mono font-semibold border border-[#F0402A] text-[#F0402A]">
                          {t.experiment.gradientFreeBadge}
                        </span>
                      )}
                    </div>
                    {results.repairRChallenge.tuning.llmDirect.rounds.map((rd) => (
                      <div key={rd.round} className="space-y-0.5 text-[11px] text-zinc-600 dark:text-zinc-300 border-t border-zinc-200 dark:border-zinc-700 pt-1.5">
                        <div>
                          <span className="font-mono font-semibold text-zinc-900 dark:text-zinc-100">
                            R{rd.round} (edits={rd.appliedEdits}, R_train={pct(rd.rTrainAcc, 1)}, val=
                            {pct(rd.valCleanAcc, 2)}):
                          </span>{' '}
                          {rd.strategySummary}
                        </div>
                        {rd.mechanismExplanationRu && (
                          <div className="text-zinc-500 dark:text-zinc-400 leading-relaxed pl-2 border-l-2 border-zinc-300 dark:border-zinc-600">
                            {rd.mechanismExplanationRu}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                )}

                {results.repairRChallenge.tuning?.llmInteractive && (
                  <div className="border border-zinc-300 dark:border-zinc-600 bg-zinc-50 dark:bg-[#1d2027] p-3.5 space-y-2 text-xs">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="font-semibold font-mono">
                        {t.experiment.llmInteractiveNotePrefix}: {results.repairRChallenge.tuning.llmInteractive.modelUsed} ·{' '}
                        {nf(results.repairRChallenge.tuning.llmInteractive.changedWeights, locale)} synapses
                        {results.repairRChallenge.tuning.llmInteractive.editsVsSlot2 !== undefined
                          ? ` (+${nf(results.repairRChallenge.tuning.llmInteractive.editsVsSlot2, locale)} vs Slot 2)`
                          : ''}
                      </div>
                      {results.repairRChallenge.tuning.llmInteractive.gradientHintsUsed === false && (
                        <span className="px-2 py-0.5 text-[10px] font-mono font-semibold border border-[#3dff8f] bg-[#05080f] text-[#3dff8f]">
                          {t.experiment.gradientFreeBadge}
                        </span>
                      )}
                    </div>
                    {results.repairRChallenge.tuning.llmInteractive.rounds.map((rd) => (
                      <div key={rd.round} className="space-y-0.5 text-[11px] text-zinc-600 dark:text-zinc-300 border-t border-zinc-200 dark:border-zinc-700 pt-1.5">
                        <div>
                          <span className="font-mono font-semibold text-zinc-900 dark:text-zinc-100">
                            Round {rd.round} (edits={rd.appliedEdits}, R_train={pct(rd.rTrainAcc, 1)}, val=
                            {pct(rd.valCleanAcc, 2)}):
                          </span>{' '}
                          {rd.strategySummary}
                        </div>
                        {rd.mechanismExplanationRu && (
                          <div className="text-zinc-500 dark:text-zinc-400 leading-relaxed pl-2 border-l-2 border-[#3dff8f]">
                            {rd.mechanismExplanationRu}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                )}

                {results.repairRChallenge.tuning?.llmInteractivePlus && (
                  <div className="border border-zinc-300 dark:border-zinc-600 bg-zinc-50 dark:bg-[#1d2027] p-3.5 space-y-2 text-xs">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="font-semibold font-mono">
                        {t.experiment.llmInteractivePlusNotePrefix}: {results.repairRChallenge.tuning.llmInteractivePlus.modelUsed} ·{' '}
                        {nf(results.repairRChallenge.tuning.llmInteractivePlus.changedWeights, locale)} synapses
                        {results.repairRChallenge.tuning.llmInteractivePlus.editsVsSlot3 !== undefined
                          ? ` (+${nf(results.repairRChallenge.tuning.llmInteractivePlus.editsVsSlot3, locale)} vs Slot 3)`
                          : ''}
                      </div>
                      {results.repairRChallenge.tuning.llmInteractivePlus.gradientHintsUsed === false && (
                        <span className="px-2 py-0.5 text-[10px] font-mono font-semibold border border-[#3dff8f] bg-[#05080f] text-[#3dff8f]">
                          {t.experiment.gradientFreeBadge}
                        </span>
                      )}
                    </div>
                    {results.repairRChallenge.tuning.llmInteractivePlus.rounds.map((rd) => (
                      <div key={rd.round} className="space-y-0.5 text-[11px] text-zinc-600 dark:text-zinc-300 border-t border-zinc-200 dark:border-zinc-700 pt-1.5">
                        <div>
                          <span className="font-mono font-semibold text-zinc-900 dark:text-zinc-100">
                            Round {rd.round}+ (edits={rd.appliedEdits}, R_train={pct(rd.rTrainAcc, 1)}, val=
                            {pct(rd.valCleanAcc, 2)}):
                          </span>{' '}
                          {rd.strategySummary}
                        </div>
                        {rd.mechanismExplanationRu && (
                          <div className="text-zinc-500 dark:text-zinc-400 leading-relaxed pl-2 border-l-2 border-[#3dff8f]">
                            {rd.mechanismExplanationRu}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                )}

                {results.repairRChallenge.tuning?.cwsr && (
                  <div className="border border-zinc-300 dark:border-zinc-600 bg-zinc-50 dark:bg-[#1d2027] p-3.5 space-y-1.5 text-xs">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="font-semibold font-mono">
                        5. CWSR P_⊥ (0 SGD · R_train CV): ratio={results.repairRChallenge.tuning.cwsr.ratio} · gamma={results.repairRChallenge.tuning.cwsr.gamma} · boost={results.repairRChallenge.tuning.cwsr.boost}
                        {results.repairRChallenge.tuning.cwsr.rPrin !== undefined ? ` · r_prin=${results.repairRChallenge.tuning.cwsr.rPrin}/96` : ''}
                        {results.repairRChallenge.tuning.cwsr.tailCount !== undefined ? ` · tail=${results.repairRChallenge.tuning.cwsr.tailCount}/82` : ''}
                      </div>
                      <span className="px-2 py-0.5 text-[10px] font-mono font-semibold border border-[#8fd8ff] bg-[#05080f] text-[#8fd8ff]">
                        {t.experiment.gradientFreeBadge}
                      </span>
                    </div>
                    <div className="text-[11px] font-mono-tabular text-zinc-600 dark:text-zinc-300">
                      2-fold R_train CV={pct(results.repairRChallenge.tuning.cwsr.cvAcc, 1)} · val5k={pct(results.repairRChallenge.tuning.cwsr.valAcc, 2)}
                      {results.repairRChallenge.tuning.cwsr.solveTimeMs !== undefined
                        ? ` · solve=${nf(results.repairRChallenge.tuning.cwsr.solveTimeMs, locale, { maximumFractionDigits: 1 })} ms`
                        : ''}
                    </div>
                  </div>
                )}

                {results.repairRChallenge.tuning?.growth && (
                  <div className="border border-zinc-300 dark:border-zinc-600 bg-zinc-50 dark:bg-[#1d2027] p-3.5 space-y-1 text-xs">
                    <div className="font-semibold font-mono">
                      6. Structural Growth (+{results.repairRChallenge.tuning.growth.kAdd} ReLU prototypes, 96 → {96 + results.repairRChallenge.tuning.growth.kAdd}, Base 100% frozen): epochs={results.repairRChallenge.tuning.growth.epochs} · lr={results.repairRChallenge.tuning.growth.lr}
                    </div>
                    <div className="text-[11px] font-mono-tabular text-zinc-600 dark:text-zinc-300">
                      2-fold R_train CV={pct(results.repairRChallenge.tuning.growth.cvAcc, 1)} · val5k={pct(results.repairRChallenge.tuning.growth.valAcc, 2)}
                    </div>
                  </div>
                )}

                {results.repairRChallenge.tuning?.sgd && (
                  <div className="border border-zinc-300 dark:border-zinc-600 bg-zinc-50 dark:bg-[#1d2027] p-3.5 space-y-1 text-xs">
                    <div className="font-semibold font-mono">
                      7. Full Adam/SGD Fine-Tuning (all weights unlocked, R_train × 12 + 1,850 replay): epochs={results.repairRChallenge.tuning.sgd.epochs} · lr={results.repairRChallenge.tuning.sgd.lr}
                    </div>
                    <div className="text-[11px] font-mono-tabular text-zinc-600 dark:text-zinc-300">
                      2-fold R_train CV={pct(results.repairRChallenge.tuning.sgd.cvAcc, 1)} · val5k={pct(results.repairRChallenge.tuning.sgd.valAcc, 2)}
                    </div>
                  </div>
                )}
                  </section>
                </>
              );
            })()}

          {/* SECTION 1: Model 1 (Base CNN) vs Naive Control across Base Domains */}
          {(sectionFilter === 'all' || sectionFilter === 'reference') && (
            <section className="border-2 border-zinc-900 dark:border-zinc-500 bg-white dark:bg-[#17191e] p-5 space-y-4">
              <div>
                <h3 className="text-sm font-semibold">{t.experiment.refSectionTitle}</h3>
                <p className="text-xs text-zinc-500 dark:text-zinc-400 mt-0.5">
                  {t.experiment.refSectionSubtitle}
                </p>
              </div>
              <div className="overflow-x-auto border border-zinc-300 dark:border-zinc-600">
                <table className="w-full text-xs border-collapse">
                  <thead>
                    <tr className="bg-zinc-100 dark:bg-[#1d2027] border-b border-zinc-300 dark:border-zinc-600 text-left">
                      <th className="py-2 px-3 font-semibold">{t.experiment.familyCol}</th>
                      <th className="py-2 px-3 font-semibold text-right">{t.experiment.naiveCol}</th>
                      <th className="py-2 px-3 font-semibold text-right">{t.experiment.refAccCol}</th>
                      <th className="py-2 px-3 font-semibold text-right">{t.experiment.wilsonCol}</th>
                      <th className="py-2 px-3 font-semibold text-right">{t.experiment.flipsCol}</th>
                      <th className="py-2 px-3 font-semibold text-right">{t.experiment.mcnemarCol}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {domainKeys.map((fam) => {
                      const ref = results.referenceCurves[fam];
                      const naive = results.naiveControlCurves[fam];
                      return (
                        <tr
                          key={fam}
                          className="border-b last:border-b-0 border-zinc-200 dark:border-zinc-700"
                        >
                          <td className="py-2 px-3 font-mono font-semibold">{fam}</td>
                          <td className="py-2 px-3 font-mono-tabular text-right text-zinc-500 dark:text-zinc-400">
                            {naive ? pct(naive.accuracy) : '—'}
                          </td>
                          <td className="py-2 px-3 font-mono-tabular text-right font-semibold text-[#F0402A]">
                            {pct(ref.accuracy)}
                          </td>
                          <td className="py-2 px-3 font-mono-tabular text-right text-zinc-500 dark:text-zinc-400">
                            {ciStr(ref.wilson95)}
                          </td>
                          <td className="py-2 px-3 font-mono-tabular text-right">
                            +{nf(ref.flipsFixed ?? 0, locale)} /{' '}
                            <span className="text-[#F0402A]">-{nf(ref.flipsBroken ?? 0, locale)}</span>
                          </td>
                          <td className="py-2 px-3 font-mono-tabular text-right text-zinc-500">
                            {formatPval(ref.mcnemarP)}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          {/* SECTION 2: Class-10 OOD ("Out of range") Rejection */}
          {(sectionFilter === 'all' || sectionFilter === 'ood') && (
            <section className="border-2 border-zinc-900 dark:border-zinc-500 bg-white dark:bg-[#17191e] p-5 space-y-4">
              <div>
                <h3 className="text-sm font-semibold">{t.experiment.oodSectionTitle}</h3>
                <p className="text-xs text-zinc-500 dark:text-zinc-400 mt-0.5">
                  {t.experiment.oodSectionSubtitle}
                </p>
              </div>
              <div className="overflow-x-auto border border-zinc-300 dark:border-zinc-600">
                <table className="w-full text-xs border-collapse">
                  <thead>
                    <tr className="bg-zinc-100 dark:bg-[#1d2027] border-b border-zinc-300 dark:border-zinc-600 text-left">
                      <th className="py-2 px-3 font-semibold">{t.experiment.detectorCol}</th>
                      <th className="py-2 px-3 font-semibold text-right">AUROC (noise)</th>
                      <th className="py-2 px-3 font-semibold text-right">AUROC (scribble)</th>
                      <th className="py-2 px-3 font-semibold text-right">AUROC (blind)</th>
                      <th className="py-2 px-3 font-semibold text-right">AUROC (fashion)</th>
                      <th className="py-2 px-3 font-semibold text-right">Top-1 OOD (blind)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {results.a8Ood.detectors.map((det) => (
                      <tr
                        key={det.method}
                        className="border-b last:border-b-0 border-zinc-200 dark:border-zinc-700"
                      >
                        <td className="py-2 px-3 font-mono font-semibold">{det.method}</td>
                        <td className="py-2 px-3 font-mono-tabular text-right">
                          {nf(det.noise.auroc, locale, { minimumFractionDigits: 3, maximumFractionDigits: 3 })}
                        </td>
                        <td className="py-2 px-3 font-mono-tabular text-right">
                          {nf(det.scribble.auroc, locale, { minimumFractionDigits: 3, maximumFractionDigits: 3 })}
                        </td>
                        <td className="py-2 px-3 font-mono-tabular text-right font-semibold">
                          {nf(det.blindScribble.auroc, locale, { minimumFractionDigits: 3, maximumFractionDigits: 3 })}
                        </td>
                        <td className="py-2 px-3 font-mono-tabular text-right">
                          {nf(det.fashion.auroc, locale, { minimumFractionDigits: 3, maximumFractionDigits: 3 })}
                        </td>
                        <td className="py-2 px-3 font-mono-tabular text-right font-semibold text-[#F0402A]">
                          {det.top1Rejection?.blindScribble !== undefined
                            ? pct(det.top1Rejection.blindScribble, 1)
                            : '—'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}
        </>
      )}

      {/* Custom JSON Batch Evaluator */}
      <section className="border-2 border-zinc-900 dark:border-zinc-500 bg-white dark:bg-[#17191e] p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-200 dark:border-zinc-700 pb-3">
          <div>
            <h3 className="text-sm font-semibold">{t.experiment.batchTitle}</h3>
            <p className="text-xs text-zinc-500 dark:text-zinc-400 mt-0.5">
              {t.experiment.batchSubtitle}
            </p>
          </div>
          <div>
            <input
              ref={fileInputRef}
              type="file"
              accept=".json,application/json"
              onChange={handleFileChange}
              className="hidden"
            />
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="flex items-center gap-1.5 px-3 py-2 text-xs font-semibold border-2 border-zinc-900 dark:border-zinc-300 hover:bg-zinc-900 hover:text-white dark:hover:bg-zinc-100 dark:hover:text-zinc-950 cursor-pointer transition-colors"
            >
              <Upload className="w-3.5 h-3.5" />
              <span>{t.experiment.uploadJson}</span>
            </button>
          </div>
        </div>

        {customError && <div className="text-xs font-medium text-[#F0402A]">{customError}</div>}

        {!customSamples ? (
          <div className="py-5 text-xs text-zinc-500 dark:text-zinc-400 border border-dashed border-zinc-300 dark:border-zinc-600 text-center">
            {t.experiment.batchEmpty}
          </div>
        ) : (
          <div className="space-y-2">
            <div className="text-xs font-mono text-zinc-600 dark:text-zinc-300">
              {customFileName} · n = {nf(customSamples.length, locale)}
            </div>
            <div className="overflow-x-auto border border-zinc-300 dark:border-zinc-600">
              <table className="w-full text-xs border-collapse">
                <thead>
                  <tr className="bg-zinc-100 dark:bg-[#1d2027] border-b border-zinc-300 dark:border-zinc-600 text-left">
                    <th className="py-2 px-3 font-semibold">{t.experiment.slotCol}</th>
                    <th className="py-2 px-3 font-semibold text-right">{t.experiment.refAccCol}</th>
                    <th className="py-2 px-3 font-semibold text-right">{t.experiment.flipsCol}</th>
                  </tr>
                </thead>
                <tbody>
                  {batchRows.map((row) => (
                    <tr
                      key={row.stateId}
                      className="border-b last:border-b-0 border-zinc-200 dark:border-zinc-700"
                    >
                      <td className="py-2 px-3 font-medium">
                        {manifest.states.find((s) => s.id === row.stateId)?.labels[locale] ?? row.label}
                      </td>
                      <td className="py-2 px-3 font-mono-tabular text-right font-semibold">
                        {pct(row.accuracy)} ({nf(row.correct, locale)}/{nf(row.total, locale)})
                      </td>
                      <td className="py-2 px-3 font-mono-tabular text-right">
                        {row.stateId === 'baseline' ? (
                          '—'
                        ) : (
                          <>
                            +{nf(row.fixedVsBase, locale)} /{' '}
                            <span className="text-[#F0402A]">-{nf(row.brokenVsBase, locale)}</span>
                          </>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </section>

      {/* Stand 3.2 Model Registry (5 Live Slots) */}
      <section className="border-2 border-zinc-900 dark:border-zinc-500 bg-white dark:bg-[#17191e] p-5 space-y-4">
        <h3 className="text-sm font-semibold">{t.experiment.slotsTitle}</h3>
        <div className="overflow-x-auto border border-zinc-300 dark:border-zinc-600">
          <table className="w-full text-xs border-collapse">
            <thead>
              <tr className="bg-zinc-100 dark:bg-[#1d2027] border-b border-zinc-300 dark:border-zinc-600 text-left">
                <th className="py-2 px-3 font-semibold">{t.experiment.slotCol}</th>
                <th className="py-2 px-3 font-semibold">{t.experiment.classCol}</th>
                <th className="py-2 px-3 font-semibold">{t.experiment.statusCol}</th>
                <th className="py-2 px-3 font-semibold text-right">{t.experiment.changedWeightsCol}</th>
                <th className="py-2 px-3 font-semibold text-right">{t.experiment.rTestCol}</th>
                <th className="py-2 px-3 font-semibold text-right">{t.experiment.testAccCol}</th>
              </tr>
            </thead>
            <tbody>
              {manifest.states.map((st) => (
                <tr
                  key={st.id}
                  className="border-b last:border-b-0 border-zinc-200 dark:border-zinc-700"
                >
                  <td className="py-2 px-3 font-medium">{st.labels[locale]}</td>
                  <td className="py-2 px-3 font-mono text-zinc-600 dark:text-zinc-300">
                    {classLabelFor(st.experimentClass)}
                  </td>
                  <td className="py-2 px-3">
                    <span
                      className={`text-xs font-medium ${
                        st.available ? 'text-zinc-900 dark:text-zinc-100' : 'text-zinc-400'
                      }`}
                    >
                      {st.available ? t.experiment.availableText : t.experiment.pendingText}
                    </span>
                  </td>
                  <td className="py-2 px-3 font-mono-tabular text-right">
                    {st.changedWeightsCount !== null ? nf(st.changedWeightsCount, locale) : '—'}
                  </td>
                  <td className="py-2 px-3 font-mono-tabular text-right font-semibold text-[#F0402A]">
                    {st.metrics?.repair_R ? pct(st.metrics.repair_R.accuracy, 1) : '—'}
                  </td>
                  <td className="py-2 px-3 font-mono-tabular text-right font-semibold">
                    {st.metrics?.mnist_test ? pct(st.metrics.mnist_test.accuracy) : '—'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
