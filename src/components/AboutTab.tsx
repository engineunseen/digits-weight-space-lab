import React from 'react';
import { ExternalLink } from 'lucide-react';
import { Locale, ModelManifest } from '../types/manifest';
import { nf, TranslationDict } from '../i18n/translations';

interface AboutTabProps {
  t: TranslationDict;
  locale: Locale;
  manifest: ModelManifest;
  onJumpToTab: (tab: 'inspect' | 'weights' | 'model' | 'experiment' | 'paper') => void;
}

export const AboutTab: React.FC<AboutTabProps> = ({
  t,
  locale,
  manifest,
  onJumpToTab,
}) => {
  return (
    <div className="space-y-6">
      {/* Page Header */}
      <div className="border-b-2 border-zinc-900 dark:border-zinc-500 pb-3 flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <h2 className="text-xl font-bold tracking-tight">{t.about.title}</h2>
          <p className="text-xs text-zinc-500 dark:text-zinc-400 mt-1">{t.about.subtitle}</p>
        </div>
        <span className="text-xs font-mono-tabular font-semibold text-[#e8210e]">
          {t.brandTitle} · {t.appVersion}
        </span>
      </div>

      {/* Dual-Brand Ecosystem Banner (Unseen Engine R&D Platform + ATDIGIT Stand & Author Hub) */}
      <section className="border-2 border-zinc-900 dark:border-zinc-500 bg-[#F4F3EF] dark:bg-[#17191e] p-5 space-y-4">
        <div className="border-b border-[#cfcdc4] dark:border-zinc-700 pb-3">
          <h3 className="text-sm font-bold tracking-tight">{t.about.overviewHeading}</h3>
          <p className="text-sm leading-relaxed text-zinc-800 dark:text-zinc-200 mt-1.5">
            {t.about.overviewText}
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {/* Brand 1: Unseen Engine */}
          <div className="border border-zinc-900 dark:border-zinc-500 bg-white dark:bg-[#1d2027] p-4 flex flex-col justify-between gap-3">
            <div className="flex items-start gap-3">
              <img
                src="/Unseen_logo.svg"
                alt="Unseen Engine"
                referrerPolicy="no-referrer"
                className="w-10 h-10 object-contain shrink-0"
              />
              <div className="space-y-1">
                <div className="text-xs font-extrabold tracking-tight text-zinc-950 dark:text-white">
                  {t.about.ecosystemUnseenTitle}
                </div>
                <p className="text-xs leading-relaxed text-zinc-600 dark:text-zinc-300">
                  {t.about.ecosystemUnseenDesc}
                </p>
              </div>
            </div>
            <div className="flex flex-wrap gap-2 pt-2 border-t border-zinc-200 dark:border-zinc-700">
              <a
                href="https://unseenengine.tech"
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-semibold border border-zinc-900 dark:border-zinc-400 hover:bg-zinc-900 hover:text-white dark:hover:bg-zinc-100 dark:hover:text-zinc-950 transition-colors"
              >
                <span>{t.about.unseenWebsiteLabel}</span>
                <ExternalLink className="w-3 h-3 shrink-0" />
              </a>
              <a
                href="https://cwsr.unseenengine.tech"
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-semibold border border-[#e8210e] text-[#e8210e] hover:bg-[#e8210e] hover:text-white transition-colors"
              >
                <span>{t.about.cwsrWebsiteLabel}</span>
                <ExternalLink className="w-3 h-3 shrink-0" />
              </a>
            </div>
          </div>

          {/* Brand 2: ATDIGIT */}
          <div className="border border-zinc-900 dark:border-zinc-500 bg-white dark:bg-[#1d2027] p-4 flex flex-col justify-between gap-3">
            <div className="flex items-start gap-3">
              <img
                src="/ATDIGIT_Logo.svg"
                alt="ATDIGIT"
                referrerPolicy="no-referrer"
                className="w-10 h-10 object-contain shrink-0"
              />
              <div className="space-y-1">
                <div className="text-xs font-extrabold tracking-tight text-zinc-950 dark:text-white">
                  {t.about.ecosystemAtdigitTitle}
                </div>
                <p className="text-xs leading-relaxed text-zinc-600 dark:text-zinc-300">
                  {t.about.ecosystemAtdigitDesc}
                </p>
              </div>
            </div>
            <div className="flex flex-wrap gap-2 pt-2 border-t border-zinc-200 dark:border-zinc-700">
              <a
                href="https://doi.org/10.5281/zenodo.24983008"
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-semibold border border-[#e8210e] text-[#e8210e] hover:bg-[#e8210e] hover:text-white transition-colors"
              >
                <span>Zenodo Preprint (DOI)</span>
                <ExternalLink className="w-3 h-3 shrink-0" />
              </a>
              <a
                href="https://github.com/engineunseen/digits-weight-space-lab"
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-semibold border border-zinc-900 dark:border-zinc-300 text-zinc-900 dark:text-zinc-100 hover:bg-zinc-900 hover:text-white dark:hover:bg-zinc-100 dark:hover:text-zinc-950 transition-colors"
              >
                <span>GitHub · SHA-256 Code</span>
                <ExternalLink className="w-3 h-3 shrink-0" />
              </a>
            </div>
          </div>
        </div>
      </section>

      {/* Paper-Ready Reproducible Specification (Goal, Logic, Why This CNN, Base Recipe, Testing, Purity) */}
      <section className="border-2 border-zinc-900 dark:border-zinc-500 bg-white dark:bg-[#17191e] p-5 space-y-4">
        <div className="border-b border-zinc-200 dark:border-zinc-800 pb-2">
          <h3 className="text-sm font-bold text-[#e8210e]">
            {t.about.paperBlueprintHeading}
          </h3>
          <p className="text-xs text-zinc-500 dark:text-zinc-400 mt-1">
            {t.about.paperBlueprintSubtitle}
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {t.about.paperCards.map((card) => (
            <div
              key={card.tag}
              className="border border-zinc-300 dark:border-zinc-600 bg-zinc-50 dark:bg-[#1d2027] p-4 space-y-2"
            >
              <div className="text-[11px] font-mono-tabular font-semibold text-[#e8210e]">
                {card.tag}
              </div>
              <div className="text-xs font-bold text-zinc-950 dark:text-zinc-50">
                {card.title}
              </div>
              <ul className="space-y-1.5 text-xs leading-relaxed text-zinc-700 dark:text-zinc-300 list-disc pl-4">
                {card.bullets.map((b, idx) => (
                  <li key={idx}>{b}</li>
                ))}
              </ul>
            </div>
          ))}
        </div>
      </section>

      {/* Chronological 6-Experiment Protocol */}
      <section className="border-2 border-zinc-900 dark:border-zinc-500 bg-white dark:bg-[#17191e] p-5 space-y-4">
        <div className="border-b border-zinc-200 dark:border-zinc-800 pb-2">
          <h3 className="text-sm font-semibold text-[#F0402A]">
            {t.about.methodologyHeading}
          </h3>
          <p className="text-xs text-zinc-500 dark:text-zinc-400 mt-1">
            {t.about.methodologySubtitle}
          </p>
        </div>
        <div className="space-y-3">
          {t.about.methodologySteps.map((item) => (
            <div
              key={item.step}
              className="border border-zinc-300 dark:border-zinc-600 bg-zinc-50 dark:bg-[#1d2027] p-4 space-y-1.5"
            >
              <div className="text-[11px] font-mono-tabular font-semibold text-[#F0402A]">
                {item.step}
              </div>
              <div className="text-xs font-semibold text-zinc-900 dark:text-zinc-100">
                {item.title}
              </div>
              <p className="text-xs leading-relaxed text-zinc-700 dark:text-zinc-300">
                {item.body}
              </p>
            </div>
          ))}
        </div>
      </section>

      {/* Recognition Rules & Scope */}
      <section className="border-2 border-zinc-900 dark:border-zinc-500 bg-white dark:bg-[#17191e] p-5 space-y-4">
        <h3 className="text-sm font-semibold border-b border-zinc-200 dark:border-zinc-800 pb-2">
          {t.about.rulesHeading}
        </h3>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div className="border border-zinc-300 dark:border-zinc-600 bg-zinc-50 dark:bg-[#1d2027] p-4 space-y-1.5">
            <div className="text-xs font-semibold text-zinc-900 dark:text-zinc-100">
              {t.about.ruleDigitsTitle}
            </div>
            <p className="text-xs leading-relaxed text-zinc-600 dark:text-zinc-300">
              {t.about.ruleDigitsDesc}
            </p>
          </div>
          <div className="border border-zinc-300 dark:border-zinc-600 bg-zinc-50 dark:bg-[#1d2027] p-4 space-y-1.5">
            <div className="text-xs font-semibold text-zinc-900 dark:text-zinc-100">
              {t.about.ruleTiltTitle}
            </div>
            <p className="text-xs leading-relaxed text-zinc-600 dark:text-zinc-300">
              {t.about.ruleTiltDesc}
            </p>
          </div>
          <div className="border border-zinc-300 dark:border-zinc-600 bg-zinc-50 dark:bg-[#1d2027] p-4 space-y-1.5">
            <div className="text-xs font-semibold text-[#F0402A]">
              {t.about.ruleOutTitle}
            </div>
            <p className="text-xs leading-relaxed text-zinc-600 dark:text-zinc-300">
              {t.about.ruleOutDesc}
            </p>
          </div>
        </div>
      </section>

      {/* Site Map: 5 Tabs */}
      <section className="border-2 border-zinc-900 dark:border-zinc-500 bg-white dark:bg-[#17191e] p-5 space-y-4">
        <h3 className="text-sm font-semibold border-b border-zinc-200 dark:border-zinc-800 pb-2">
          {t.about.siteMapHeading}
        </h3>
        <div className="divide-y divide-zinc-200 dark:divide-zinc-800 border border-zinc-300 dark:border-zinc-600">
          {(
            [
              { id: 'inspect', label: t.nav.inspect, desc: t.about.tabInspectDesc, clickable: true },
              { id: 'weights', label: t.nav.weights, desc: t.about.tabWeightsDesc, clickable: true },
              { id: 'model', label: t.nav.model, desc: t.about.tabModelDesc, clickable: true },
              { id: 'experiment', label: t.nav.experiment, desc: t.about.tabExperimentDesc, clickable: true },
              { id: 'paper', label: t.nav.paper, desc: t.about.tabPaperDesc, clickable: true },
              { id: 'about', label: t.nav.about, desc: t.about.tabAboutDesc, clickable: false },
            ] as const
          ).map((item) => (
            <div
              key={item.id}
              className="grid grid-cols-1 sm:grid-cols-[190px_1fr] items-baseline gap-2 p-3 text-xs"
            >
              <div>
                {item.clickable ? (
                  <button
                    type="button"
                    onClick={() => onJumpToTab(item.id)}
                    className="font-semibold text-zinc-900 dark:text-zinc-100 hover:text-[#F0402A] underline underline-offset-4 cursor-pointer text-left"
                  >
                    {item.label}
                  </button>
                ) : (
                  <span className="font-semibold text-[#F0402A]">{item.label}</span>
                )}
              </div>
              <div className="text-zinc-600 dark:text-zinc-300 leading-relaxed">
                {item.desc}
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* Top Bar 6 Model Slots Map */}
      <section className="border-2 border-zinc-900 dark:border-zinc-500 bg-white dark:bg-[#17191e] p-5 space-y-4">
        <div>
          <h3 className="text-sm font-semibold">{t.about.modelsHeading}</h3>
          <p className="text-xs text-zinc-500 dark:text-zinc-400 mt-0.5">
            {t.about.modelsSubtitle}
          </p>
        </div>
        <div className="overflow-x-auto border border-zinc-300 dark:border-zinc-600">
          <table className="w-full text-xs border-collapse">
            <thead>
              <tr className="bg-zinc-100 dark:bg-[#1d2027] border-b border-zinc-300 dark:border-zinc-600 text-left">
                <th className="py-2 px-3 font-semibold">{t.experiment.slotCol}</th>
                <th className="py-2 px-3 font-semibold">{t.experiment.statusCol}</th>
                <th className="py-2 px-3 font-semibold">{t.experiment.classCol}</th>
                <th className="py-2 px-3 font-semibold text-right">{t.model.paramsLabel}</th>
                <th className="py-2 px-3 font-semibold text-right">{t.experiment.changedWeightsCol}</th>
                <th className="py-2 px-3 font-semibold text-right">{t.experiment.testAccCol}</th>
              </tr>
            </thead>
            <tbody>
              {manifest.states.map((st) => (
                <tr
                  key={st.id}
                  className="border-b last:border-b-0 border-zinc-200 dark:border-zinc-800"
                >
                  <td className="py-2.5 px-3 font-semibold whitespace-nowrap">
                    {st.labels[locale]}
                  </td>
                  <td className="py-2.5 px-3 whitespace-nowrap">
                    <span
                      className={`font-semibold ${
                        st.available
                          ? 'text-zinc-900 dark:text-zinc-100'
                          : 'text-zinc-400 dark:text-zinc-500'
                      }`}
                    >
                      {st.available ? t.experiment.availableText : t.experiment.pendingText}
                    </span>
                  </td>
                  <td className="py-2.5 px-3 text-zinc-600 dark:text-zinc-300 leading-snug">
                    {st.method ? st.method[locale] : '—'}
                  </td>
                  <td className="py-2.5 px-3 font-mono-tabular text-right whitespace-nowrap">
                    {st.parameterCount ? nf(st.parameterCount, locale) : '—'}
                  </td>
                  <td className="py-2.5 px-3 font-mono-tabular text-right whitespace-nowrap">
                    {st.changedWeightsCount !== null ? nf(st.changedWeightsCount, locale) : '—'}
                  </td>
                  <td className="py-2.5 px-3 font-mono-tabular text-right font-semibold whitespace-nowrap">
                    {st.metrics?.mnist_test
                      ? `${nf(st.metrics.mnist_test.accuracy * 100, locale, {
                          minimumFractionDigits: 2,
                          maximumFractionDigits: 2,
                        })}%`
                      : '—'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Author & Ecosystem Colophon (Unified across unseenengine.tech, cwsr.unseenengine.tech, digits.unseenengine.tech) */}
      <footer className="border-t-2 border-zinc-900 dark:border-zinc-500 pt-4 pb-2 flex flex-wrap items-center justify-between gap-3 text-[11px] font-mono-tabular text-zinc-600 dark:text-zinc-400">
        <div>
          <span className="font-semibold text-zinc-900 dark:text-zinc-200">
            Andrew Turtsevych (Andrii G. Turtsevych)
          </span>{' '}
          · Independent Researcher (UNSEEN ENGINE · ATDIGIT Research Lab) · ORCID:{' '}
          <a
            href="https://orcid.org/0009-0006-3537-2332"
            target="_blank"
            rel="noopener noreferrer"
            className="underline underline-offset-4 hover:text-[#e8210e]"
          >
            0009-0006-3537-2332
          </a>{' '}
          · Turtsevych (2026) CWSR / Inverse Defect Heritage (1995–1997) · {manifest.model.id}
        </div>
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <a
            href="https://unseenengine.tech"
            target="_blank"
            rel="noopener noreferrer"
            className="underline underline-offset-4 hover:text-[#e8210e]"
          >
            unseenengine.tech
          </a>
          <span aria-hidden="true">·</span>
          <a
            href="https://cwsr.unseenengine.tech"
            target="_blank"
            rel="noopener noreferrer"
            className="underline underline-offset-4 hover:text-[#e8210e]"
          >
            cwsr.unseenengine.tech
          </a>
        </div>
      </footer>
    </div>
  );
};
