import React, { useEffect, useMemo, useRef, useState } from 'react';
import { X } from 'lucide-react';
import { CNN_OOD_CLASS, DecodedCnnWeights } from '../lib/cnn64';
import { Locale, NetworkStateEntry } from '../types/manifest';
import { nf, TranslationDict } from '../i18n/translations';

interface WeightsTabProps {
  t: TranslationDict;
  locale: Locale;
  isDark: boolean;
  weights: DecodedCnnWeights;
  activeState: NetworkStateEntry;
}

function renderKernel3x3ToCanvas(
  canvas: HTMLCanvasElement,
  kernel9: Float32Array,
  isDark: boolean
) {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  let maxAbs = 0;
  for (let i = 0; i < 9; i++) {
    const a = Math.abs(kernel9[i]);
    if (a > maxAbs) maxAbs = a;
  }
  const scale = maxAbs > 1e-8 ? maxAbs : 1;

  const img = ctx.createImageData(3, 3);
  for (let y = 0; y < 3; y++) {
    for (let x = 0; x < 3; x++) {
      const idx = y * 3 + x;
      const w = kernel9[idx] / scale;
      const mag = Math.min(1, Math.abs(w));
      let r: number;
      let g: number;
      let b: number;
      if (w >= 0) {
        const lum = isDark ? Math.round(70 + mag * 185) : Math.round(230 - mag * 215);
        r = lum;
        g = lum;
        b = lum;
      } else {
        // Negative kernel entry tinted gently with muted neutral contrast
        const lum = isDark ? Math.round(45 - mag * 30) : Math.round(240 + mag * 15);
        r = isDark ? lum + Math.round(mag * 40) : Math.round(235 - mag * 50);
        g = lum - Math.round(mag * 18);
        b = lum - Math.round(mag * 18);
      }
      img.data[idx * 4] = Math.max(0, Math.min(255, r));
      img.data[idx * 4 + 1] = Math.max(0, Math.min(255, g));
      img.data[idx * 4 + 2] = Math.max(0, Math.min(255, b));
      img.data[idx * 4 + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

const ConvKernelTile: React.FC<{
  index: number;
  kernel: Float32Array;
  bias: number;
  locale: Locale;
  isDark: boolean;
  isSelected: boolean;
  onSelect: () => void;
}> = ({ index, kernel, bias, locale, isDark, isSelected, onSelect }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    if (canvasRef.current) {
      renderKernel3x3ToCanvas(canvasRef.current, kernel, isDark);
    }
  }, [kernel, isDark]);

  return (
    <button
      type="button"
      onClick={onSelect}
      className={`group relative border p-2 bg-white dark:bg-[#17191e] cursor-pointer text-left transition-colors ${
        isSelected
          ? 'border-2 border-[#F0402A]'
          : 'border-zinc-300 dark:border-zinc-600 hover:border-zinc-900 dark:hover:border-zinc-200'
      }`}
    >
      <canvas
        ref={canvasRef}
        width={3}
        height={3}
        className="w-full aspect-square block border border-zinc-200 dark:border-zinc-700"
        style={{ imageRendering: 'pixelated' }}
      />
      <div className="mt-1.5 flex items-center justify-between text-[10px] font-mono-tabular text-zinc-500 dark:text-zinc-400">
        <span>f{index}</span>
        <span>
          b={nf(bias, locale, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
        </span>
      </div>
    </button>
  );
};

export const WeightsTab: React.FC<WeightsTabProps> = ({
  t,
  locale,
  isDark,
  weights,
  activeState,
}) => {
  const [classFilter, setClassFilter] = useState<number | 'all'>('all');
  const [sortMode, setSortMode] = useState<'index' | 'abs'>('index');
  const [selectedConvIdx, setSelectedConvIdx] = useState<number | null>(null);
  const [selectedHiddenIdx, setSelectedHiddenIdx] = useState<number | null>(null);
  const enlargedCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const H = weights.hiddenDim;
  const C = weights.numClasses;

  const diffMap = useMemo(() => {
    const map = new Map<string, { w0: number; wNew: number; dW: number }>();
    if (activeState.diff?.changedSynapsesW2) {
      for (const item of activeState.diff.changedSynapsesW2) {
        map.set(`${item.classIdx}:${item.neuronIdx}`, {
          w0: item.w0,
          wNew: item.wNew,
          dW: item.dW,
        });
      }
    }
    return map;
  }, [activeState]);

  const hasDiffMode = diffMap.size > 0;

  const headRows = useMemo(() => {
    const rows: Array<{
      id: string;
      classIdx: number;
      neuronIdx: number;
      value: number;
      diff?: { w0: number; wNew: number; dW: number };
    }> = [];

    for (let k = 0; k < C; k++) {
      if (classFilter !== 'all' && k !== classFilter) continue;
      const base = k * H;
      for (let j = 0; j < H; j++) {
        rows.push({
          id: `c${k === CNN_OOD_CLASS ? 'OOD' : k}·h${j}`,
          classIdx: k,
          neuronIdx: j,
          value: weights.headW[base + j],
          diff: diffMap.get(`${k}:${j}`),
        });
      }
    }

    if (sortMode === 'abs') {
      rows.sort((a, b) => Math.abs(b.value) - Math.abs(a.value));
    }
    return rows;
  }, [weights, C, H, classFilter, sortMode, diffMap]);

  const maxAbsHead = useMemo(() => {
    let m = 0;
    for (let i = 0; i < weights.headW.length; i++) {
      const a = Math.abs(weights.headW[i]);
      if (a > m) m = a;
    }
    return m > 0 ? m : 1;
  }, [weights]);

  const conv1Kernels = useMemo(() => {
    const arr: Float32Array[] = [];
    for (let oc = 0; oc < weights.c1Channels; oc++) {
      arr.push(weights.conv1W.subarray(oc * 9, (oc + 1) * 9));
    }
    return arr;
  }, [weights]);

  useEffect(() => {
    if (selectedConvIdx !== null && enlargedCanvasRef.current) {
      renderKernel3x3ToCanvas(
        enlargedCanvasRef.current,
        conv1Kernels[selectedConvIdx],
        isDark
      );
    }
  }, [selectedConvIdx, conv1Kernels, isDark]);

  const selectedConvStats = useMemo(() => {
    if (selectedConvIdx === null) return null;
    const slice = conv1Kernels[selectedConvIdx];
    let min = Infinity;
    let max = -Infinity;
    let sumSq = 0;
    for (let i = 0; i < 9; i++) {
      const v = slice[i];
      if (v < min) min = v;
      if (v > max) max = v;
      sumSq += v * v;
    }
    return {
      bias: weights.conv1b[selectedConvIdx],
      l2: Math.sqrt(sumSq),
      min,
      max,
      values: Array.from(slice),
    };
  }, [selectedConvIdx, conv1Kernels, weights]);

  return (
    <div className="space-y-8">
      {/* Section 1: Scrollable W_head Table (11 x H synapses) */}
      <section className="border-2 border-zinc-900 dark:border-zinc-500 bg-white dark:bg-[#17191e] p-5 sm:p-6 space-y-4">
        <div className="flex flex-wrap items-baseline justify-between gap-3 border-b border-zinc-200 dark:border-zinc-800 pb-3">
          <div>
            <h2 className="text-base font-semibold tracking-tight">{t.weights.w2Title}</h2>
            <p className="text-xs text-zinc-500 dark:text-zinc-400 mt-0.5">
              {t.weights.w2Subtitle} ({nf(C, locale)} × {nf(H, locale)} ={' '}
              {nf(C * H, locale)})
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-4 text-xs text-zinc-600 dark:text-zinc-400">
            <span className="inline-flex items-center gap-1.5">
              <span className="w-3 h-3 inline-block bg-zinc-900 dark:bg-zinc-100" />
              {t.weights.signLegendPos}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-3 h-3 inline-block border border-zinc-400 dark:border-zinc-600 hatch-negative text-zinc-900 dark:text-zinc-100" />
              {t.weights.signLegendNeg}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-3 h-3 inline-block border-2 border-[#F0402A]" />
              {t.weights.signLegendChanged}
            </span>
          </div>
        </div>

        {/* Filter & Sort Controls (0..9 + OOD 10) */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-1">
            <button
              type="button"
              onClick={() => setClassFilter('all')}
              className={`px-2.5 py-1.5 text-xs font-medium border cursor-pointer whitespace-nowrap shrink-0 transition-colors ${
                classFilter === 'all'
                  ? 'bg-zinc-900 text-white border-zinc-900 dark:bg-zinc-100 dark:text-zinc-950 dark:border-zinc-100'
                  : 'border-zinc-300 dark:border-zinc-600 hover:border-zinc-900 dark:hover:border-zinc-300'
              }`}
            >
              {t.weights.filterAllClasses}
            </button>
            {Array.from({ length: C }, (_, k) => (
              <button
                key={k}
                type="button"
                onClick={() => setClassFilter(k)}
                className={`px-2.5 py-1.5 text-xs font-mono-tabular font-medium border cursor-pointer whitespace-nowrap shrink-0 transition-colors ${
                  classFilter === k
                    ? 'bg-zinc-900 text-white border-zinc-900 dark:bg-zinc-100 dark:text-zinc-950 dark:border-zinc-100'
                    : 'border-zinc-300 dark:border-zinc-600 hover:border-zinc-900 dark:hover:border-zinc-300'
                }`}
              >
                {k === CNN_OOD_CLASS ? t.weights.oodClassShort : k}
              </button>
            ))}
          </div>

          <div className="flex items-center border border-zinc-300 dark:border-zinc-600">
            <button
              type="button"
              onClick={() => setSortMode('index')}
              className={`px-3 py-1.5 text-xs font-medium cursor-pointer whitespace-nowrap shrink-0 ${
                sortMode === 'index'
                  ? 'bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-950'
                  : 'hover:bg-zinc-100 dark:hover:bg-zinc-800'
              }`}
            >
              {t.weights.sortByOrder}
            </button>
            <button
              type="button"
              onClick={() => setSortMode('abs')}
              className={`px-3 py-1.5 text-xs font-medium border-l border-zinc-300 dark:border-zinc-600 cursor-pointer whitespace-nowrap shrink-0 ${
                sortMode === 'abs'
                  ? 'bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-950'
                  : 'hover:bg-zinc-100 dark:hover:bg-zinc-800'
              }`}
            >
              {t.weights.sortByAbsWeight}
            </button>
          </div>
        </div>

        {/* Scrollable Head Table */}
        <div className="max-h-[400px] overflow-y-auto border border-zinc-300 dark:border-zinc-600">
          <table className="w-full text-xs border-collapse">
            <thead className="sticky top-0 z-10 bg-zinc-100 dark:bg-[#1d2027] border-b border-zinc-300 dark:border-zinc-600">
              <tr>
                <th className="py-2 px-3 text-left font-semibold">{t.weights.colSynapse}</th>
                <th className="py-2 px-3 text-right font-semibold">{t.weights.colClass}</th>
                <th className="py-2 px-3 text-right font-semibold">{t.weights.colNeuron}</th>
                <th className="py-2 px-3 text-right font-semibold">{t.weights.colW2}</th>
                {hasDiffMode && (
                  <>
                    <th className="py-2 px-3 text-right font-semibold">{t.weights.colW0}</th>
                    <th className="py-2 px-3 text-right font-semibold">{t.weights.colDW}</th>
                  </>
                )}
                <th className="py-2 px-3 w-44 text-left font-semibold">± |W|</th>
              </tr>
            </thead>
            <tbody>
              {headRows.map((row) => {
                const isPos = row.value >= 0;
                const pct = (Math.abs(row.value) / maxAbsHead) * 100;
                const isModified = Boolean(row.diff && row.diff.dW !== 0);
                const isNeuronSelected = selectedHiddenIdx === row.neuronIdx;
                return (
                  <tr
                    key={row.id}
                    onClick={() => setSelectedHiddenIdx(row.neuronIdx)}
                    className={`border-b border-zinc-200 dark:border-zinc-800 cursor-pointer ${
                      isModified
                        ? 'outline-2 -outline-offset-2 outline-[#F0402A]'
                        : isNeuronSelected
                        ? 'bg-zinc-100 dark:bg-zinc-800/70'
                        : 'hover:bg-zinc-50 dark:hover:bg-zinc-900/50'
                    }`}
                  >
                    <td className="py-1.5 px-3 font-mono-tabular font-medium">{row.id}</td>
                    <td className="py-1.5 px-3 font-mono-tabular text-right">
                      {row.classIdx === CNN_OOD_CLASS
                        ? t.weights.oodClassShort
                        : nf(row.classIdx, locale)}
                    </td>
                    <td className="py-1.5 px-3 font-mono-tabular text-right">
                      h{row.neuronIdx}
                    </td>
                    <td className="py-1.5 px-3 font-mono-tabular text-right">
                      {row.value >= 0 ? '+' : ''}
                      {nf(row.value, locale, {
                        minimumFractionDigits: 4,
                        maximumFractionDigits: 4,
                      })}
                    </td>
                    {hasDiffMode && (
                      <>
                        <td className="py-1.5 px-3 font-mono-tabular text-right text-zinc-500">
                          {row.diff
                            ? nf(row.diff.w0, locale, {
                                minimumFractionDigits: 4,
                                maximumFractionDigits: 4,
                              })
                            : '—'}
                        </td>
                        <td className="py-1.5 px-3 font-mono-tabular text-right font-semibold text-[#F0402A]">
                          {row.diff
                            ? `${row.diff.dW >= 0 ? '+' : ''}${nf(row.diff.dW, locale, {
                                minimumFractionDigits: 4,
                                maximumFractionDigits: 4,
                              })}`
                            : '0'}
                        </td>
                      </>
                    )}
                    <td className="py-1.5 px-3">
                      <div className="h-3 w-full bg-zinc-100 dark:bg-[#1d2027] border border-zinc-300 dark:border-zinc-600 overflow-hidden">
                        <div
                          className={`h-full ${
                            isPos
                              ? 'bg-zinc-900 dark:bg-zinc-100'
                              : 'hatch-negative text-zinc-900 dark:text-zinc-100'
                          }`}
                          style={{ width: `${Math.max(1.5, pct)}%` }}
                        />
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Section 2: Conv1 3x3 Filters (12 kernels) */}
      <section className="border-2 border-zinc-900 dark:border-zinc-500 bg-white dark:bg-[#17191e] p-5 sm:p-6 space-y-4">
        <div className="flex flex-wrap items-baseline justify-between gap-3 border-b border-zinc-200 dark:border-zinc-800 pb-3">
          <div>
            <h2 className="text-base font-semibold tracking-tight">
              {t.weights.convTitle} ({nf(weights.c1Channels, locale)} × 3×3)
            </h2>
            <p className="text-xs text-zinc-500 dark:text-zinc-400 mt-0.5">
              {t.weights.convSubtitle}
            </p>
          </div>
        </div>

        <div className="grid grid-cols-4 sm:grid-cols-8 gap-2.5">
          {conv1Kernels.map((kernel, idx) => (
            <ConvKernelTile
              key={idx}
              index={idx}
              kernel={kernel}
              bias={weights.conv1b[idx]}
              locale={locale}
              isDark={isDark}
              isSelected={selectedConvIdx === idx}
              onSelect={() => setSelectedConvIdx(idx)}
            />
          ))}
        </div>
      </section>

      {/* Enlarged Conv1 3x3 Kernel Modal */}
      {selectedConvIdx !== null && selectedConvStats && (
        <div
          className="fixed inset-0 z-50 bg-black/60 flex items-center justify-center p-4"
          onClick={() => setSelectedConvIdx(null)}
        >
          <div
            className="w-full max-w-md border-2 border-zinc-900 dark:border-zinc-100 bg-white dark:bg-[#17191e] p-6 space-y-5"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-zinc-200 dark:border-zinc-800 pb-3">
              <h3 className="text-base font-semibold font-mono-tabular">
                {t.weights.filterDialogTitle} f{selectedConvIdx}
              </h3>
              <button
                type="button"
                onClick={() => setSelectedConvIdx(null)}
                aria-label={t.weights.close}
                className="p-1 border border-zinc-300 dark:border-zinc-600 hover:border-[#F0402A] hover:text-[#F0402A] cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="flex gap-5 items-start">
              <canvas
                ref={enlargedCanvasRef}
                width={3}
                height={3}
                className="w-[144px] h-[144px] border-2 border-zinc-900 dark:border-zinc-500 shrink-0"
                style={{ imageRendering: 'pixelated' }}
              />
              <dl className="flex-1 space-y-2 text-xs">
                <div className="flex justify-between border-b border-zinc-200 dark:border-zinc-800 pb-1">
                  <dt className="text-zinc-500">{t.weights.biasLabel}</dt>
                  <dd className="font-mono-tabular">
                    {nf(selectedConvStats.bias, locale, {
                      minimumFractionDigits: 4,
                      maximumFractionDigits: 4,
                    })}
                  </dd>
                </div>
                <div className="flex justify-between border-b border-zinc-200 dark:border-zinc-800 pb-1">
                  <dt className="text-zinc-500">{t.weights.normLabel}</dt>
                  <dd className="font-mono-tabular">
                    {nf(selectedConvStats.l2, locale, {
                      minimumFractionDigits: 4,
                      maximumFractionDigits: 4,
                    })}
                  </dd>
                </div>
                <div className="flex justify-between border-b border-zinc-200 dark:border-zinc-800 pb-1">
                  <dt className="text-zinc-500">{t.weights.minMaxLabel}</dt>
                  <dd className="font-mono-tabular">
                    {nf(selectedConvStats.min, locale, {
                      minimumFractionDigits: 3,
                      maximumFractionDigits: 3,
                    })}{' '}
                    /{' '}
                    {nf(selectedConvStats.max, locale, {
                      minimumFractionDigits: 3,
                      maximumFractionDigits: 3,
                    })}
                  </dd>
                </div>
              </dl>
            </div>

            <div className="space-y-2">
              <div className="text-xs font-semibold">{t.weights.outgoingWeightsLabel}</div>
              <div className="grid grid-cols-3 gap-1.5">
                {selectedConvStats.values.map((v, idx) => (
                  <div
                    key={idx}
                    className="border border-zinc-300 dark:border-zinc-600 p-2 text-center font-mono-tabular text-xs font-semibold"
                  >
                    {v >= 0 ? '+' : ''}
                    {nf(v, locale, { minimumFractionDigits: 3, maximumFractionDigits: 3 })}
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
