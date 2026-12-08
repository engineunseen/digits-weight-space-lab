import React from 'react';
import { Locale, ModelManifest, NetworkStateEntry } from '../types/manifest';
import { nf, TranslationDict } from '../i18n/translations';

interface ModelCardTabProps {
  t: TranslationDict;
  locale: Locale;
  manifest: ModelManifest;
  activeState: NetworkStateEntry;
}

export const ModelCardTab: React.FC<ModelCardTabProps> = ({
  t,
  locale,
  manifest,
  activeState,
}) => {
  const { dataset, model } = manifest;
  const testM = activeState.metrics?.mnist_test ?? null;
  const valM = activeState.metrics?.mnist_val ?? null;
  const cost = activeState.cost ?? null;
  const isBase = activeState.id === 'baseline';
  const paramCount = activeState.parameterCount ?? model.architecture.parameterCount;
  const hiddenDim = activeState.hiddenDim ?? model.architecture.layers[1] ?? 96;
  const dm = activeState.domainMetrics;

  const formatBytes = (bytes: number) => {
    if (bytes >= 1024 * 1024) {
      return `${nf(bytes / (1024 * 1024), locale, {
        minimumFractionDigits: 2,
        maximumFractionDigits: 2,
      })} MB`;
    }
    return `${nf(bytes / 1024, locale, {
      minimumFractionDigits: 1,
      maximumFractionDigits: 1,
    })} KB`;
  };

  const fmtPct = (v?: number) =>
    v !== undefined
      ? `${nf(v * 100, locale, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}%`
      : '—';

  return (
    <div className="space-y-6">
      <div className="border-b-2 border-zinc-900 dark:border-zinc-500 pb-4 flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <h2 className="text-xl font-bold tracking-tight">{t.model.title}</h2>
          <p className="text-xs text-zinc-500 dark:text-zinc-400 mt-1">{t.model.subtitle}</p>
        </div>
        <span className="text-xs font-mono-tabular font-semibold text-[#F0402A]">
          {activeState.labels[locale]}
        </span>
      </div>

      {/* Selected Model Role Banner */}
      <section className="border-2 border-zinc-900 dark:border-zinc-500 bg-white dark:bg-[#17191e] p-5 space-y-3">
        <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-zinc-200 dark:border-zinc-800 pb-2">
          <h3 className="text-sm font-semibold">
            {isBase ? t.model.baseRoleTitle : t.model.derivedRoleTitle}
          </h3>
          <span className="text-xs font-mono-tabular text-zinc-500 dark:text-zinc-400">
            {t.model.roleHeading}: {activeState.labels[locale]}
          </span>
        </div>
        <p className="text-xs leading-relaxed text-zinc-700 dark:text-zinc-300">
          {activeState.method
            ? activeState.method[locale]
            : isBase
            ? t.model.baseRoleDesc
            : t.model.derivedRoleDesc}
        </p>
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 pt-1 text-xs">
          <div className="border border-zinc-300 dark:border-zinc-600 bg-zinc-50 dark:bg-[#1d2027] p-3">
            <div className="text-zinc-500 dark:text-zinc-400">{t.model.paramsLabel}</div>
            <div className="font-mono-tabular font-semibold text-base mt-0.5">
              {nf(paramCount, locale)}
            </div>
          </div>
          <div className="border border-zinc-300 dark:border-zinc-600 bg-zinc-50 dark:bg-[#1d2027] p-3">
            <div className="text-zinc-500 dark:text-zinc-400">{t.model.hiddenLayerLabel}</div>
            <div className="font-mono-tabular font-semibold text-base mt-0.5">
              h = {nf(hiddenDim, locale)}
            </div>
          </div>
          <div className="border border-zinc-300 dark:border-zinc-600 bg-zinc-50 dark:bg-[#1d2027] p-3">
            <div className="text-zinc-500 dark:text-zinc-400">{t.model.changedWeightsLabel}</div>
            <div className="font-mono-tabular font-semibold text-base mt-0.5 text-[#F0402A]">
              {activeState.changedWeightsCount !== null
                ? nf(activeState.changedWeightsCount, locale)
                : '0'}
            </div>
          </div>
        </div>
        <div className="text-[11px] leading-relaxed text-zinc-600 dark:text-zinc-400 border-t border-zinc-200 dark:border-zinc-800 pt-2.5">
          <strong className="text-zinc-900 dark:text-zinc-100">{t.model.scopeRuleLabel}:</strong>{' '}
          {t.model.scopeRuleText}
        </div>
      </section>

      {/* Multi-Domain Per-Model Accuracies Strip */}
      {dm && (
        <section className="border-2 border-zinc-900 dark:border-zinc-500 bg-white dark:bg-[#17191e] p-5 space-y-3">
          <h3 className="text-sm font-semibold border-b border-zinc-200 dark:border-zinc-800 pb-2">
            {t.model.domainMetricsHeading} · {activeState.labels[locale]}
          </h3>
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3 text-xs">
            {(
              [
                { label: t.model.domainClean, val: dm.clean, accent: false },
                { label: t.model.domainNarrow, val: dm.narrow, accent: false },
                { label: t.model.domainSquashed, val: dm.squashed, accent: false },
                { label: t.model.domainRot45, val: dm.rot45, accent: false },
                { label: t.model.domainThick, val: dm.thick, accent: false },
                { label: t.model.domainBlindOod, val: dm.blindOod, accent: true },
              ] as const
            ).map((item) => (
              <div
                key={item.label}
                className="border border-zinc-300 dark:border-zinc-600 bg-zinc-50 dark:bg-[#1d2027] p-2.5 space-y-1"
              >
                <div className="text-[11px] text-zinc-500 dark:text-zinc-400 truncate" title={item.label}>
                  {item.label}
                </div>
                <div
                  className={`font-mono-tabular font-bold text-sm ${
                    item.accent && item.val !== undefined ? 'text-[#F0402A]' : ''
                  }`}
                >
                  {fmtPct(item.val)}
                </div>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* Measured Metrics + Cost KPI Grid */}
      {(testM || cost) && (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          {/* Metrics */}
          {testM && (
            <section className="border-2 border-zinc-900 dark:border-zinc-500 bg-white dark:bg-[#17191e] p-5 space-y-4">
              <h3 className="text-sm font-semibold border-b border-zinc-200 dark:border-zinc-800 pb-2">
                {t.model.metricsHeading}
              </h3>
              <dl className="space-y-2.5 text-xs">
                <div className="flex items-baseline justify-between gap-4">
                  <dt className="text-zinc-500 dark:text-zinc-400">{t.model.testAccLabel}</dt>
                  <dd className="text-lg font-bold font-mono-tabular text-[#F0402A]">
                    {nf(testM.accuracy * 100, locale, {
                      minimumFractionDigits: 2,
                      maximumFractionDigits: 2,
                    })}
                    % ({nf(testM.correct, locale)} / {nf(testM.n, locale)})
                  </dd>
                </div>
                <div className="flex items-baseline justify-between gap-4">
                  <dt className="text-zinc-500 dark:text-zinc-400">{t.model.wilsonLabel}</dt>
                  <dd className="font-mono-tabular font-medium">
                    [
                    {nf(testM.wilson95[0] * 100, locale, {
                      minimumFractionDigits: 2,
                      maximumFractionDigits: 2,
                    })}
                    %,{' '}
                    {nf(testM.wilson95[1] * 100, locale, {
                      minimumFractionDigits: 2,
                      maximumFractionDigits: 2,
                    })}
                    %]
                  </dd>
                </div>
                <div className="flex items-baseline justify-between gap-4">
                  <dt className="text-zinc-500 dark:text-zinc-400">{t.model.valAccLabel}</dt>
                  <dd className="font-mono-tabular">
                    {valM
                      ? `${nf(valM.accuracy * 100, locale, {
                          minimumFractionDigits: 2,
                          maximumFractionDigits: 2,
                        })}% (${nf(valM.correct, locale)} / ${nf(valM.n, locale)})`
                      : '—'}
                  </dd>
                </div>
                <div className="flex items-baseline justify-between gap-4">
                  <dt className="text-zinc-500 dark:text-zinc-400">{t.model.testLossLabel}</dt>
                  <dd className="font-mono-tabular">
                    {nf(testM.loss, locale, {
                      minimumFractionDigits: 4,
                      maximumFractionDigits: 4,
                    })}
                  </dd>
                </div>
                {activeState.metrics?.repair_R && (
                  <>
                    <div className="border-t border-zinc-200 dark:border-zinc-800 pt-2.5 flex items-baseline justify-between gap-4">
                      <dt className="text-zinc-500 dark:text-zinc-400">
                        {t.model.repairRTestLabel}
                      </dt>
                      <dd className="text-base font-bold font-mono-tabular text-[#F0402A]">
                        {nf(activeState.metrics.repair_R.accuracy * 100, locale, {
                          minimumFractionDigits: 1,
                          maximumFractionDigits: 1,
                        })}
                        % ({nf(activeState.metrics.repair_R.correct, locale)} /{' '}
                        {nf(activeState.metrics.repair_R.n, locale)})
                      </dd>
                    </div>
                    {activeState.metrics.repair_R.rTrainAccuracy !== undefined && (
                      <div className="flex items-baseline justify-between gap-4">
                        <dt className="text-zinc-500 dark:text-zinc-400">
                          {t.model.repairRTrainLabel}
                        </dt>
                        <dd className="font-mono-tabular">
                          {nf(activeState.metrics.repair_R.rTrainAccuracy * 100, locale, {
                            minimumFractionDigits: 1,
                            maximumFractionDigits: 1,
                          })}
                          %
                        </dd>
                      </div>
                    )}
                  </>
                )}
              </dl>
            </section>
          )}

          {/* Compute Cost */}
          {cost && (
            <section className="border-2 border-zinc-900 dark:border-zinc-500 bg-white dark:bg-[#17191e] p-5 space-y-4">
              <h3 className="text-sm font-semibold border-b border-zinc-200 dark:border-zinc-800 pb-2">
                {t.model.costHeading}
              </h3>
              <dl className="space-y-2.5 text-xs">
                <div className="flex items-baseline justify-between gap-4">
                  <dt className="text-zinc-500 dark:text-zinc-400">{t.model.trainTimeLabel}</dt>
                  <dd className="font-mono-tabular font-semibold">
                    {nf(cost.wallTimeSeconds, locale, {
                      minimumFractionDigits: 2,
                      maximumFractionDigits: 3,
                    })}{' '}
                    s
                  </dd>
                </div>
                <div className="flex items-baseline justify-between gap-4">
                  <dt className="text-zinc-500 dark:text-zinc-400">{t.model.hardwareLabel}</dt>
                  <dd
                    className="font-mono-tabular text-right truncate max-w-[260px]"
                    title={`${cost.runtime} · ${cost.hardware}`}
                  >
                    {cost.runtime} · {cost.hardware}
                  </dd>
                </div>
                <div className="flex items-baseline justify-between gap-4">
                  <dt className="text-zinc-500 dark:text-zinc-400">{t.model.trainFlopsLabel}</dt>
                  <dd className="font-mono-tabular">
                    {nf(cost.trainFlopsEstimate / 1e9, locale, {
                      minimumFractionDigits: 2,
                      maximumFractionDigits: 2,
                    })}{' '}
                    GFLOPs
                  </dd>
                </div>
                <div className="flex items-baseline justify-between gap-4">
                  <dt className="text-zinc-500 dark:text-zinc-400">{t.model.inferFlopsLabel}</dt>
                  <dd className="font-mono-tabular">
                    {nf(cost.inferenceFlopsPerSample, locale)} FLOPs
                  </dd>
                </div>
                <div className="flex items-baseline justify-between gap-4">
                  <dt className="text-zinc-500 dark:text-zinc-400">{t.model.peakMemLabel}</dt>
                  <dd className="font-mono-tabular">{formatBytes(cost.peakMemoryBytes)}</dd>
                </div>
              </dl>
            </section>
          )}
        </div>
      )}

      {/* Dataset, Architecture, Training Recipe */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <section className="border border-zinc-300 dark:border-zinc-600 bg-white dark:bg-[#17191e] p-5 space-y-3">
          <h3 className="text-sm font-semibold border-b border-zinc-200 dark:border-zinc-800 pb-2">
            {t.model.datasetHeading}
          </h3>
          <dl className="space-y-2 text-xs">
            <div>
              <dt className="text-zinc-500 dark:text-zinc-400">{t.model.splitsLabel}</dt>
              <dd className="font-mono-tabular mt-0.5">
                {nf(dataset.trainSplit, locale)} / {nf(dataset.valSplit, locale)} /{' '}
                {nf(dataset.testSplit, locale)} ({nf(dataset.inputDimensions[0], locale)}×
                {nf(dataset.inputDimensions[1], locale)})
              </dd>
            </div>
            {dataset.oodNote && (
              <div>
                <dd className="text-[11px] leading-relaxed text-zinc-600 dark:text-zinc-400">
                  {dataset.oodNote}
                </dd>
              </div>
            )}
            <div>
              <dt className="text-zinc-500 dark:text-zinc-400">{t.model.sourceLabel}</dt>
              <dd className="font-mono-tabular text-[11px] break-all mt-0.5">{dataset.canonicalUrl}</dd>
            </div>
            <div>
              <dt className="text-zinc-500 dark:text-zinc-400">{t.model.citationLabel}</dt>
              <dd className="text-[11px] leading-relaxed mt-0.5">{dataset.citation}</dd>
            </div>
          </dl>
        </section>

        <section className="border border-zinc-300 dark:border-zinc-600 bg-white dark:bg-[#17191e] p-5 space-y-3">
          <h3 className="text-sm font-semibold border-b border-zinc-200 dark:border-zinc-800 pb-2">
            {t.model.archHeading}
          </h3>
          <dl className="space-y-2 text-xs">
            <div>
              <dt className="text-zinc-500 dark:text-zinc-400">{t.model.archValueLabel}</dt>
              <dd className="font-mono-tabular mt-0.5">
                {model.architecture.type} · 4096→{hiddenDim}→11 ({model.architecture.hiddenActivation},{' '}
                {model.architecture.outputActivation})
              </dd>
            </div>
            <div>
              <dt className="text-zinc-500 dark:text-zinc-400">{t.model.paramsLabel}</dt>
              <dd className="font-mono-tabular font-semibold mt-0.5">
                {nf(paramCount, locale)}
              </dd>
            </div>
            <div>
              <dt className="text-zinc-500 dark:text-zinc-400">{t.model.breakdownLabel}</dt>
              <dd className="font-mono-tabular text-[11px] mt-0.5">
                {Object.entries(model.architecture.breakdown)
                  .map(([k, v]) => `${k}: ${nf(v, locale)}`)
                  .join(' · ')}
              </dd>
            </div>
          </dl>
        </section>

        <section className="border border-zinc-300 dark:border-zinc-600 bg-white dark:bg-[#17191e] p-5 space-y-3">
          <h3 className="text-sm font-semibold border-b border-zinc-200 dark:border-zinc-800 pb-2">
            {t.model.recipeHeading}
          </h3>
          <dl className="space-y-2 text-xs">
            <div>
              <dt className="text-zinc-500 dark:text-zinc-400">{t.model.optimizerLabel}</dt>
              <dd className="font-mono-tabular mt-0.5">
                {model.trainingRecipe.optimizer}, lr={model.trainingRecipe.learningRate}, wd=
                {model.trainingRecipe.weightDecay}, batch={nf(model.trainingRecipe.batchSize, locale)}
              </dd>
            </div>
            <div>
              <dt className="text-zinc-500 dark:text-zinc-400">{t.model.seedLabel}</dt>
              <dd className="font-mono-tabular mt-0.5">{nf(model.seed, locale)}</dd>
            </div>
            <div>
              <dt className="text-zinc-500 dark:text-zinc-400">{t.model.epochsLabel}</dt>
              <dd className="font-mono-tabular mt-0.5">
                {nf(model.trainingRecipe.bestEpoch, locale)} /{' '}
                {nf(model.trainingRecipe.epochsExecuted, locale)} (max{' '}
                {nf(model.trainingRecipe.maxEpochs, locale)})
              </dd>
            </div>
            <div>
              <dt className="text-zinc-500 dark:text-zinc-400">{t.model.augmentationLabel}</dt>
              <dd className="font-mono-tabular mt-0.5">{model.trainingRecipe.augmentation}</dd>
            </div>
          </dl>
        </section>
      </div>

      {/* 11-Class Confusion Matrix (rows 0..9 true digits, cols 0..9 + Out 10) */}
      {testM && (
        <section className="border-2 border-zinc-900 dark:border-zinc-500 bg-white dark:bg-[#17191e] p-5 space-y-4">
          <div>
            <h3 className="text-sm font-semibold">{t.model.confusionHeading}</h3>
            <p className="text-xs text-zinc-500 dark:text-zinc-400 mt-0.5">
              {t.model.confusionSubtitle}
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full min-w-[600px] text-xs font-mono-tabular border-collapse border border-zinc-300 dark:border-zinc-600">
              <thead>
                <tr className="bg-zinc-100 dark:bg-[#1d2027] border-b border-zinc-300 dark:border-zinc-600">
                  <th className="py-2 px-2 text-left border-r border-zinc-300 dark:border-zinc-600">
                    {t.model.trueAxis} \ {t.model.predAxis}
                  </th>
                  {Array.from({ length: dataset.numClasses }, (_, k) => (
                    <th
                      key={k}
                      className="py-2 px-2 text-right border-r last:border-r-0 border-zinc-300 dark:border-zinc-600"
                    >
                      {k === 10 ? t.weights.oodClassShort : k}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {testM.confusionMatrix.slice(0, 10).map((row, r) => (
                  <tr
                    key={r}
                    className="border-b last:border-b-0 border-zinc-200 dark:border-zinc-800"
                  >
                    <th className="py-1.5 px-2 text-left bg-zinc-50 dark:bg-[#1d2027] border-r border-zinc-300 dark:border-zinc-600">
                      {r}
                    </th>
                    {row.map((val, c) => {
                      const isDiag = r === c;
                      const hasErr = !isDiag && val > 0;
                      return (
                        <td
                          key={c}
                          className={`py-1.5 px-2 text-right border-r last:border-r-0 border-zinc-200 dark:border-zinc-800 ${
                            isDiag
                              ? 'font-bold bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-950'
                              : hasErr
                              ? 'text-[#F0402A] font-semibold'
                              : 'text-zinc-400 dark:text-zinc-600'
                          }`}
                        >
                          {nf(val, locale)}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* SHA-256 Hashes & Scripts */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <section className="lg:col-span-8 border border-zinc-300 dark:border-zinc-600 bg-white dark:bg-[#17191e] p-5 space-y-3">
          <h3 className="text-sm font-semibold">{t.model.hashesHeading}</h3>
          <div className="overflow-x-auto">
            <table className="w-full text-xs border-collapse">
              <thead>
                <tr className="border-b border-zinc-300 dark:border-zinc-600 text-left">
                  <th className="py-1.5 pr-3 font-semibold">{t.model.fileCol}</th>
                  <th className="py-1.5 pr-3 font-semibold text-right">{t.model.sizeCol}</th>
                  <th className="py-1.5 font-semibold">{t.model.shaCol}</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(dataset.files).map(([name, rec]) => (
                  <tr
                    key={name}
                    className="border-b border-zinc-200 dark:border-zinc-800"
                  >
                    <td className="py-1.5 pr-3 font-mono-tabular">{name}</td>
                    <td className="py-1.5 pr-3 font-mono-tabular text-right">
                      {formatBytes(rec.gz_size_bytes)}
                    </td>
                    <td className="py-1.5 font-mono-tabular text-[11px] break-all text-zinc-600 dark:text-zinc-400">
                      {rec.gz_sha256}
                    </td>
                  </tr>
                ))}
                {activeState.weightsFile && activeState.weightsSha256 && (
                  <tr>
                    <td className="py-1.5 pr-3 font-mono-tabular">{activeState.weightsFile}</td>
                    <td className="py-1.5 pr-3 font-mono-tabular text-right">
                      {activeState.weightsSizeBytes
                        ? formatBytes(activeState.weightsSizeBytes)
                        : '—'}
                    </td>
                    <td className="py-1.5 font-mono-tabular text-[11px] break-all text-zinc-600 dark:text-zinc-400">
                      {activeState.weightsSha256}
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </section>

        <section className="lg:col-span-4 border border-zinc-300 dark:border-zinc-600 bg-white dark:bg-[#17191e] p-5 space-y-3">
          <h3 className="text-sm font-semibold">{t.model.scriptsHeading}</h3>
          <ul className="space-y-2 text-xs font-mono-tabular">
            {Object.entries(model.scripts).map(([key, scriptPath]) => (
              <li
                key={key}
                className="flex items-center justify-between border-b last:border-b-0 border-zinc-200 dark:border-zinc-800 pb-1.5"
              >
                <span className="text-zinc-500">{key}</span>
                <span>{scriptPath}</span>
              </li>
            ))}
          </ul>
        </section>
      </div>
    </div>
  );
};
