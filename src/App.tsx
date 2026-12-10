import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Sun, Moon, Globe } from 'lucide-react';
import { decodeCnnWeightsPayload, DecodedCnnWeights, CnnWeightsPayload } from './lib/cnn64';
import { TRANSLATIONS } from './i18n/translations';
import { Locale, ModelManifest, NetworkStateEntry, SavedSample } from './types/manifest';
import { InspectTab } from './components/InspectTab';
import { WeightsTab } from './components/WeightsTab';
import { ModelCardTab } from './components/ModelCardTab';
import { ExperimentTab } from './components/ExperimentTab';
import { PaperTab } from './components/PaperTab';
import { AboutTab } from './components/AboutTab';
import {
  loadSamplesFromIndexedDb,
  loadSamplesFromLocalStorage,
  saveSamplesToIndexedDb,
  saveSamplesToLocalStorage,
} from './lib/sampleStorage';

type TabId = 'inspect' | 'weights' | 'model' | 'experiment' | 'paper' | 'about';

const TAB_ORDER: TabId[] = ['inspect', 'weights', 'model', 'experiment', 'about'];
const LOCALE_CYCLE: Locale[] = ['en', 'ru', 'uk'];

class ErrorBoundary extends React.Component<
  { children: React.ReactNode; fallbackMessage: string; onReset: () => void; retryLabel: string },
  { hasError: boolean; message: string }
> {
  constructor(props: any) {
    super(props);
    this.state = { hasError: false, message: '' };
  }
  static getDerivedStateFromError(error: Error) {
    return { hasError: true, message: error.message };
  }
  render() {
    if (this.state.hasError) {
      return (
        <div className="border-2 border-[#F0402A] bg-white dark:bg-[#17191e] p-6 space-y-3 text-center">
          <p className="text-sm font-medium text-[#F0402A]">
            {this.props.fallbackMessage} ({this.state.message})
          </p>
          <button
            type="button"
            onClick={() => {
              this.setState({ hasError: false, message: '' });
              this.props.onReset();
            }}
            className="px-4 py-2 text-xs font-semibold border-2 border-zinc-900 dark:border-zinc-200 cursor-pointer"
          >
            {this.props.retryLabel}
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}

async function safeFetchJson<T>(url: string, htmlFallbackMessage: string): Promise<T> {
  const resp = await fetch(url, { cache: 'no-store' });
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  const text = await resp.text();
  if (text.trimStart().startsWith('<')) {
    throw new Error(htmlFallbackMessage);
  }
  return JSON.parse(text) as T;
}

export default function App() {
  const [locale, setLocale] = useState<Locale>('en');
  const [isDark, setIsDark] = useState<boolean>(false);
  const [activeTab, setActiveTab] = useState<TabId>('inspect');

  const [manifest, setManifest] = useState<ModelManifest | null>(null);
  const [activeStateId, setActiveStateId] = useState<string>('baseline');
  const [weightsCache, setWeightsCache] = useState<Record<string, DecodedCnnWeights>>({});
  const [loading, setLoading] = useState<boolean>(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [stubNotice, setStubNotice] = useState<string | null>(null);

  const [savedSamples, setSavedSamples] = useState<SavedSample[]>(() =>
    loadSamplesFromLocalStorage()
  );
  const samplesMutatedRef = useRef<boolean>(false);

  useEffect(() => {
    let cancelled = false;
    loadSamplesFromIndexedDb().then((idbSamples) => {
      if (cancelled || samplesMutatedRef.current || !idbSamples || idbSamples.length === 0) {
        return;
      }
      setSavedSamples((prev) => {
        if (prev.length >= idbSamples.length) return prev;
        const existingIds = new Set(prev.map((s) => s.id));
        const recovered = idbSamples.filter((s) => !existingIds.has(s.id));
        return recovered.length > 0 ? [...prev, ...recovered] : prev;
      });
    });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    saveSamplesToLocalStorage(savedSamples);
    void saveSamplesToIndexedDb(savedSamples);
  }, [savedSamples]);

  const t = TRANSLATIONS[locale];
  const htmlFallbackErrorRef = useRef(t.htmlFallbackError);
  htmlFallbackErrorRef.current = t.htmlFallbackError;

  useEffect(() => {
    document.documentElement.classList.toggle('dark', isDark);
  }, [isDark]);

  useEffect(() => {
    document.documentElement.lang = locale;
  }, [locale]);

  const loadManifestAndDefaultWeights = useCallback(async () => {
    setLoading(true);
    setLoadError(null);
    setStubNotice(null);
    try {
      const mData = await safeFetchJson<ModelManifest>(
        '/manifest.json',
        htmlFallbackErrorRef.current
      );
      setManifest(mData);

      const firstAvailable = mData.states.find((s) => s.available && s.weightsFile);
      if (!firstAvailable || !firstAvailable.weightsFile) {
        throw new Error('No available weights state in manifest.json');
      }

      const wPayload = await safeFetchJson<CnnWeightsPayload>(
        firstAvailable.weightsFile,
        htmlFallbackErrorRef.current
      );
      const decoded = decodeCnnWeightsPayload(wPayload);

      setWeightsCache({ [firstAvailable.id]: decoded });
      setActiveStateId(firstAvailable.id);
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : 'Unknown error');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadManifestAndDefaultWeights();
  }, [loadManifestAndDefaultWeights]);

  const cycleLanguage = () => {
    const idx = LOCALE_CYCLE.indexOf(locale);
    const next = LOCALE_CYCLE[(idx + 1) % LOCALE_CYCLE.length];
    setLocale(next);
  };

  const handleSelectState = async (stateEntry: NetworkStateEntry) => {
    if (!stateEntry.available || !stateEntry.weightsFile) {
      setStubNotice(`${stateEntry.labels[locale]} — ${t.nextStageStub}`);
      return;
    }
    setStubNotice(null);
    if (weightsCache[stateEntry.id]) {
      setActiveStateId(stateEntry.id);
      return;
    }
    try {
      const payload = await safeFetchJson<CnnWeightsPayload>(
        stateEntry.weightsFile,
        t.htmlFallbackError
      );
      const decoded = decodeCnnWeightsPayload(payload);
      setWeightsCache((prev) => ({ ...prev, [stateEntry.id]: decoded }));
      setActiveStateId(stateEntry.id);
    } catch (err) {
      setStubNotice(err instanceof Error ? err.message : t.loadError);
    }
  };

  const activeState = useMemo(() => {
    if (!manifest) return null;
    return (
      manifest.states.find((s) => s.id === activeStateId) ??
      manifest.states[0] ??
      null
    );
  }, [manifest, activeStateId]);

  const activeWeights = weightsCache[activeStateId] ?? null;
  const showStateBar =
    (activeTab === 'inspect' || activeTab === 'weights' || activeTab === 'model') &&
    Boolean(manifest);

  return (
    <div className="min-h-screen flex flex-col bg-white text-zinc-950 dark:bg-[#121317] dark:text-zinc-100">
      {/* Strict 3-Zone Top Bar with Unseen Engine Logo (height matched to title), Version, 5 Tabs, Theme & Language */}
      <header className="border-b-2 border-zinc-900 dark:border-zinc-500 bg-white dark:bg-[#17191e]">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 h-12 flex items-center justify-between gap-3">
          {/* Zone 1: Compact Brand Lockup (Unseen_logo.svg height-matched to uppercase title + version) */}
          <button
            type="button"
            onClick={() => setActiveTab('inspect')}
            className="flex items-center gap-2 whitespace-nowrap shrink-0 cursor-pointer text-left"
          >
            <img
              src="/Unseen_logo.svg"
              alt="UNSEEN ENGINE"
              referrerPolicy="no-referrer"
              className="h-4 w-4 sm:h-[18px] sm:w-[18px] object-contain shrink-0"
            />
            <span className="text-xs sm:text-sm font-bold tracking-tight uppercase leading-none">
              {t.brandTitle}
            </span>
            <span className="text-[11px] font-mono-tabular font-semibold text-[#F0402A] leading-none">
              {t.appVersion}
            </span>
          </button>

          {/* Zone 2: 5 single-line nav links */}
          <nav className="hidden lg:flex items-center gap-5 xl:gap-6 text-sm font-medium">
            {TAB_ORDER.map((tab) => {
              const isActive = activeTab === tab;
              return (
                <button
                  key={tab}
                  type="button"
                  onClick={() => setActiveTab(tab)}
                  className={`py-3.5 border-b-2 -mb-[2px] whitespace-nowrap shrink-0 cursor-pointer transition-colors ${
                    isActive
                      ? 'border-[#F0402A] text-zinc-950 dark:text-white font-semibold'
                      : 'border-transparent text-zinc-500 dark:text-zinc-400 hover:text-zinc-950 dark:hover:text-white'
                  }`}
                >
                  {t.nav[tab]}
                </button>
              );
            })}
          </nav>

          {/* Zone 3: Theme Toggle + Language Toggle side-by-side */}
          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => setIsDark((prev) => !prev)}
              aria-label={t.theme.toggleLabel}
              className="flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium border border-zinc-400 dark:border-zinc-600 bg-white dark:bg-[#1d2027] hover:border-zinc-900 dark:hover:border-zinc-200 whitespace-nowrap shrink-0 cursor-pointer transition-colors"
            >
              {isDark ? <Sun className="w-3.5 h-3.5" /> : <Moon className="w-3.5 h-3.5" />}
              <span className="hidden sm:inline">{isDark ? t.theme.light : t.theme.dark}</span>
            </button>

            <button
              type="button"
              onClick={cycleLanguage}
              aria-label="Switch language (EN / RU / UK)"
              className="flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-mono-tabular font-semibold border-2 border-zinc-900 dark:border-zinc-300 hover:bg-zinc-900 hover:text-white dark:hover:bg-zinc-100 dark:hover:text-zinc-950 whitespace-nowrap shrink-0 cursor-pointer transition-colors"
            >
              <Globe className="w-3.5 h-3.5" />
              <span>{t.langButtonLabel}</span>
            </button>
          </div>
        </div>

        {/* Tablet & Mobile Nav Row */}
        <nav className="lg:hidden border-t border-zinc-200 dark:border-zinc-700 px-4 flex items-center gap-5 overflow-x-auto text-xs font-medium">
          {TAB_ORDER.map((tab) => {
            const isActive = activeTab === tab;
            return (
              <button
                key={tab}
                type="button"
                onClick={() => setActiveTab(tab)}
                className={`py-2 border-b-2 whitespace-nowrap shrink-0 cursor-pointer ${
                  isActive
                    ? 'border-[#F0402A] text-zinc-950 dark:text-white font-semibold'
                    : 'border-transparent text-zinc-500 dark:text-zinc-400'
                }`}
              >
                {t.nav[tab]}
              </button>
            );
          })}
        </nav>
      </header>

      {/* Compact Model Bar (shown on Inspect, Weights, and Model Card tabs) */}
      {showStateBar && manifest && (
        <div className="border-b border-zinc-300 dark:border-zinc-700 bg-zinc-50 dark:bg-[#15171c]">
          <div className="max-w-7xl mx-auto px-4 sm:px-6 py-1.5 flex flex-wrap items-center gap-2">
            <span className="text-xs font-medium text-zinc-500 dark:text-zinc-400 mr-1 whitespace-nowrap">
              {t.stateLabel}:
            </span>
            <div className="flex flex-wrap items-center border border-zinc-900 dark:border-zinc-600 bg-white dark:bg-[#1a1c22]">
              {manifest.states.map((st) => {
                const isSelected = st.id === activeStateId;
                return (
                  <button
                    key={st.id}
                    type="button"
                    onClick={() => handleSelectState(st)}
                    className={`px-2.5 py-1 text-xs font-medium border-r last:border-r-0 border-zinc-300 dark:border-zinc-600 whitespace-nowrap shrink-0 cursor-pointer transition-colors ${
                      isSelected
                        ? 'bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-950 font-semibold'
                        : st.available
                        ? 'text-zinc-800 dark:text-zinc-200 hover:bg-zinc-100 dark:hover:bg-zinc-700/60'
                        : 'text-zinc-400 dark:text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300'
                    }`}
                  >
                    {st.labels[locale]}
                  </button>
                );
              })}
            </div>
            {stubNotice && (
              <span className="text-xs font-medium text-[#F0402A] ml-1">
                {stubNotice}
              </span>
            )}
          </div>
        </div>
      )}

      {/* Main Content */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-4 sm:py-5">
        <ErrorBoundary
          fallbackMessage={t.loadError}
          onReset={loadManifestAndDefaultWeights}
          retryLabel={t.retryLoad}
        >
          {loading ? (
            <div className="border-2 border-zinc-900 dark:border-zinc-500 bg-white dark:bg-[#17191e] p-12 text-center text-sm font-mono-tabular">
              {t.loadingManifest}
            </div>
          ) : loadError || !manifest || !activeState || !activeWeights ? (
            <div className="border-2 border-[#F0402A] bg-white dark:bg-[#17191e] p-8 text-center space-y-4">
              <p className="text-sm font-medium text-[#F0402A]">
                {t.loadError} {loadError ? `(${loadError})` : ''}
              </p>
              <button
                type="button"
                onClick={loadManifestAndDefaultWeights}
                className="px-4 py-2 text-xs font-semibold border-2 border-zinc-900 dark:border-zinc-200 cursor-pointer"
              >
                {t.retryLoad}
              </button>
            </div>
          ) : (
            <>
              <div className={activeTab === 'inspect' ? 'block' : 'hidden'}>
                <InspectTab
                  t={t}
                  locale={locale}
                  isDark={isDark}
                  weights={activeWeights}
                  activeStateId={activeState.id}
                  savedSamples={savedSamples}
                  onSaveSample={(sample) => {
                    samplesMutatedRef.current = true;
                    setSavedSamples((prev) => [sample, ...prev]);
                  }}
                  onImportSamples={(incoming) => {
                    samplesMutatedRef.current = true;
                    setSavedSamples((prev) => {
                      const existingIds = new Set(prev.map((s) => s.id));
                      const merged = incoming.filter((s) => !existingIds.has(s.id));
                      return [...merged, ...prev];
                    });
                  }}
                  onRemoveSample={(id) => {
                    samplesMutatedRef.current = true;
                    setSavedSamples((prev) => prev.filter((s) => s.id !== id));
                  }}
                  onClearSamples={() => {
                    samplesMutatedRef.current = true;
                    setSavedSamples([]);
                  }}
                />
              </div>
              {activeTab === 'weights' && (
                <WeightsTab
                  t={t}
                  locale={locale}
                  isDark={isDark}
                  weights={activeWeights}
                  activeState={activeState}
                />
              )}
              {activeTab === 'model' && (
                <ModelCardTab
                  t={t}
                  locale={locale}
                  manifest={manifest}
                  activeState={activeState}
                />
              )}
              {activeTab === 'experiment' && (
                <ExperimentTab
                  t={t}
                  locale={locale}
                  manifest={manifest}
                  weightsCache={weightsCache}
                />
              )}
              {activeTab === 'paper' && (
                <PaperTab
                  t={t}
                  locale={locale}
                  manifest={manifest}
                />
              )}
              {activeTab === 'about' && (
                <AboutTab
                  t={t}
                  locale={locale}
                  manifest={manifest}
                  onJumpToTab={(tab) => setActiveTab(tab)}
                />
              )}
            </>
          )}
        </ErrorBoundary>
      </main>
    </div>
  );
}
