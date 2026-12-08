import { Locale } from '../types/manifest';

export function nf(
  value: number,
  locale: Locale,
  options?: Intl.NumberFormatOptions
): string {
  const intlLocale =
    locale === 'ru' ? 'ru-RU' : locale === 'uk' ? 'uk-UA' : 'en-US';
  return new Intl.NumberFormat(intlLocale, options).format(value);
}

export interface TranslationDict {
  brandTitle: string;
  appVersion: string;
  nav: {
    inspect: string;
    weights: string;
    model: string;
    experiment: string;
    paper: string;
    about: string;
  };
  theme: {
    light: string;
    dark: string;
    toggleLabel: string;
  };
  langButtonLabel: string;
  stateLabel: string;
  nextStageStub: string;
  loadingManifest: string;
  loadError: string;
  htmlFallbackError: string;
  retryLoad: string;
  inspect: {
    canvasTitle: string;
    canvasHint: string;
    scopeRule: string;
    clear: string;
    undo: string;
    redo: string;
    draw: string;
    eraser: string;
    invert: string;
    strokeWidth: string;
    pxUnit: string;
    networkInputTitle: string;
    networkInputEmpty: string;
    minStrokeWarning: string;
    polarityInvertedNote: string;
    bboxLabel: string;
    comLabel: string;
    activePxLabel: string;
    resultTitle: string;
    singleAttemptNote: string;
    top1Label: string;
    oodLabel: string;
    confidenceLabel: string;
    logitLabel: string;
    probsTitle: string;
    probsHint: string;
    drawPrompt: string;
    whatNetworkSees: string;
    conv1MapsTitle: string;
    hiddenGridTitle: string;
    hiddenGridLegendPos: string;
    hiddenGridLegendZero: string;
    topContribTitle: string;
    selectedClassPrefix: string;
    colNeuron: string;
    colActivation: string;
    colWeightW2: string;
    colContribution: string;
    saveSectionTitle: string;
    trueLabelPrompt: string;
    saveExample: string;
    savedCountLabel: string;
    copyJson: string;
    copied: string;
    clearSaved: string;
    savedEmpty: string;
    predictedPrefix: string;
    truePrefix: string;
    mismatchLabel: string;
    removeSample: string;
    downloadJson: string;
    importJson: string;
    savedFeedback: string;
    confirmClearPrompt: string;
    confirmRemovePrompt: string;
    confirmYes: string;
    confirmCancel: string;
    importError: string;
    cursorBrush: string;
    cursorCross: string;
    cursorToggleTitle: string;
    mismatchesCountLabel: string;
    browserProtectedNote: string;
    importSummaryPrefix: string;
    importAddedLabel: string;
    importAlreadyPresentLabel: string;
    rulerFree: string;
    rulerOrtho: string;
    rulerDiag: string;
    diagAngleTitle: string;
    diagPreset45: string;
    diagPreset60: string;
    diagPreset72: string;
    diagPreset30: string;
    diagPresetAll8: string;
    lineStyleSolid: string;
    lineStyleDashed: string;
    inkBrightnessLabel: string;
    pinTemplate: string;
    resetToTemplate: string;
    clearTemplate: string;
    templatePinnedHint: string;
    previewModalTitle: string;
    savedModelPredLabel: string;
    currentModelPredLabel: string;
    clickToEnlargeHint: string;
    prevSample: string;
    nextSample: string;
    dashDensityLabel: string;
    responseModeCnn: string;
    responseModeLlm: string;
    responseModeBadgeOoc: string;
    askGeminiBtn: string;
    askingGeminiBtn: string;
    geminiPromptHint: string;
    geminiReasoningLabel: string;
    geminiCostMeta: string;
    geminiCompareCnn: string;
    geminiOutdatedNote: string;
    geminiCornerBtn: string;
    geminiChatTitle: string;
    geminiEmptyChat: string;
    geminiSendCurrent: string;
    geminiClearChat: string;
    geminiHtmlError: string;
    geminiProbsToggle: string;
    geminiUserSentLabel: string;
    geminiTimeoutError: string;
    geminiModelHydrogen: string;
    geminiModelFlashLite: string;
    geminiSwitchToLiteBtn: string;
    geminiRetryBtn: string;
    geminiDragHint: string;
    geminiResetPos: string;
    diagDragCanvasHint: string;
    diagDualAxisLabel: string;
    diagDoneBtn: string;
    diagPostalLabel: string;
    rightTabProbs: string;
    rightTabCollect: string;
    saveAndNextTemplate: string;
    saveAndClearCanvas: string;
    collectBlock1Short: string;
    collectBlock1Title: string;
    collectBlock1Hint: string;
    collectBlock2Short: string;
    collectBlock2Title: string;
    collectBlock2Hint: string;
    collectBlock3Short: string;
    collectBlock3Title: string;
    collectBlock3Hint: string;
    collectBlock4Short: string;
    collectBlock4Title: string;
    collectBlock4Hint: string;
    collectCurrentTarget: string;
    collectVariantOf: string;
    collectNotDigitRow: string;
    collectDigitPrefix: string;
    collectSaveOnly: string;
    collectResetPlan: string;
    collectResetPlanConfirm: string;
    collectInspectDone: string;
    collectUnpinForBlock4: string;
    collectBlock4PinWarning: string;
    collectAllDoneBanner: string;
    sendToProjectBtn: string;
    sendingToProjectBtn: string;
    sentToProjectPrefix: string;
    sentToProjectErr: string;
  };
  weights: {
    w2Title: string;
    w2Subtitle: string;
    filterAllClasses: string;
    filterClassPrefix: string;
    oodClassShort: string;
    sortByOrder: string;
    sortByAbsWeight: string;
    signLegendPos: string;
    signLegendNeg: string;
    signLegendChanged: string;
    colSynapse: string;
    colClass: string;
    colNeuron: string;
    colW2: string;
    colW0: string;
    colDW: string;
    convTitle: string;
    convSubtitle: string;
    filterDialogTitle: string;
    biasLabel: string;
    normLabel: string;
    minMaxLabel: string;
    outgoingWeightsLabel: string;
    close: string;
  };
  model: {
    title: string;
    subtitle: string;
    roleHeading: string;
    baseRoleTitle: string;
    baseRoleDesc: string;
    derivedRoleTitle: string;
    derivedRoleDesc: string;
    changedWeightsLabel: string;
    hiddenLayerLabel: string;
    scopeRuleLabel: string;
    scopeRuleText: string;
    domainMetricsHeading: string;
    domainClean: string;
    domainNarrow: string;
    domainSquashed: string;
    domainRot45: string;
    domainThick: string;
    domainBlindOod: string;
    datasetHeading: string;
    sourceLabel: string;
    citationLabel: string;
    splitsLabel: string;
    archHeading: string;
    archValueLabel: string;
    paramsLabel: string;
    breakdownLabel: string;
    recipeHeading: string;
    optimizerLabel: string;
    seedLabel: string;
    epochsLabel: string;
    augmentationLabel: string;
    metricsHeading: string;
    testAccLabel: string;
    wilsonLabel: string;
    valAccLabel: string;
    testLossLabel: string;
    costHeading: string;
    trainTimeLabel: string;
    hardwareLabel: string;
    trainFlopsLabel: string;
    inferFlopsLabel: string;
    peakMemLabel: string;
    confusionHeading: string;
    confusionSubtitle: string;
    trueAxis: string;
    predAxis: string;
    hashesHeading: string;
    fileCol: string;
    sizeCol: string;
    shaCol: string;
    scriptsHeading: string;
    repairRHeading: string;
    repairRTestLabel: string;
    repairRTrainLabel: string;
  };
  experiment: {
    title: string;
    subtitle: string;
    loadingResults: string;
    goalLabel: string;
    goalText: string;
    filterAll: string;
    filterRef: string;
    filterOod: string;
    kpiRefTitle: string;
    kpiSquashShearTitle: string;
    kpiOodTitle: string;
    kpiSeriesTitle: string;
    kpiSeriesSub: string;
    visualTitle: string;
    visualSubtitle: string;
    refSectionTitle: string;
    refSectionSubtitle: string;
    familyCol: string;
    naiveCol: string;
    refAccCol: string;
    wilsonCol: string;
    flipsCol: string;
    mcnemarCol: string;
    oodSectionTitle: string;
    oodSectionSubtitle: string;
    detectorCol: string;
    batchTitle: string;
    batchSubtitle: string;
    uploadJson: string;
    batchEmpty: string;
    batchError: string;
    slotsTitle: string;
    slotCol: string;
    classCol: string;
    statusCol: string;
    changedWeightsCol: string;
    testAccCol: string;
    availableText: string;
    pendingText: string;
    classFilterRef: string;
    classFilterClassic: string;
    classFilterCwsr: string;
    classFilterExpert: string;
    classFilterInteractive: string;
    classFilterExpandOod: string;
    filterRepairR: string;
    repairRTitle: string;
    repairRSubtitle: string;
    rTestCol: string;
    rTrainCol: string;
    rBlocksCol: string;
    blindOodCol: string;
    timeCol: string;
    llmNotePrefix: string;
    llmInteractiveNotePrefix: string;
    llmInteractivePlusNotePrefix: string;
    stageBPendingNote: string;
    stageAInteractivePendingNote: string;
    stageACwsrDeferredNote: string;
    gradientFreeBadge: string;
    histTitle: string;
    histSubtitle: string;
    histModeOverview: string;
    histModeBreakdown: string;
    histModeBlocks: string;
    histRTestLabel: string;
    histMnistLabel: string;
    histBlindOodLabel: string;
    histFixedLabel: string;
    histKeptLabel: string;
    histBrokenLabel: string;
    histErrorLabel: string;
    histQueuedBadge: string;
    histQueuedDesc: string;
    histInteractiveQueuedBadge: string;
    histInteractiveQueuedDesc: string;
    histCwsrQueuedBadge: string;
    histCwsrQueuedDesc: string;
    histLeaderBadge: string;
    histOverallLeaderFull: string;
    histWeightSpaceLeaderBadge: string;
    histWeightSpaceLeaderFull: string;
    histModifiedLabel: string;
    histDeltaVsBase: string;
    histTakeawaySolvedLabel: string;
    histTakeawaySolvedBody: string;
    histTakeawayMnistLabel: string;
    histTakeawayMnistBody: string;
    histTakeawayTradeoffLabel: string;
    histTakeawayTradeoffBody: string;
  };
  about: {
    title: string;
    subtitle: string;
    overviewHeading: string;
    overviewText: string;
    ecosystemUnseenTitle: string;
    ecosystemUnseenDesc: string;
    ecosystemAtdigitTitle: string;
    ecosystemAtdigitDesc: string;
    unseenWebsiteLabel: string;
    cwsrWebsiteLabel: string;
    paperBlueprintHeading: string;
    paperBlueprintSubtitle: string;
    paperCards: Array<{
      tag: string;
      title: string;
      bullets: string[];
    }>;
    methodologyHeading: string;
    methodologySubtitle: string;
    methodologySteps: Array<{
      step: string;
      title: string;
      body: string;
    }>;
    rulesHeading: string;
    ruleDigitsTitle: string;
    ruleDigitsDesc: string;
    ruleTiltTitle: string;
    ruleTiltDesc: string;
    ruleOutTitle: string;
    ruleOutDesc: string;
    siteMapHeading: string;
    tabInspectDesc: string;
    tabWeightsDesc: string;
    tabModelDesc: string;
    tabExperimentDesc: string;
    tabPaperDesc: string;
    tabAboutDesc: string;
    modelsHeading: string;
    modelsSubtitle: string;
    linksHeading: string;
    websiteLabel: string;
    youtubeLabel: string;
  };
}

export const TRANSLATIONS: Record<Locale, TranslationDict> = {
  en: {
    brandTitle: 'UNSEEN ENGINE · WEIGHT-SPACE LAB',
    appVersion: 'v4.1.0',
    nav: {
      inspect: 'Inspect',
      weights: 'Weights',
      model: 'Model Card',
      experiment: 'Benchmarks',
      paper: 'Paper',
      about: 'About',
    },
    theme: {
      light: 'Light',
      dark: 'Dark',
      toggleLabel: 'Theme',
    },
    langButtonLabel: 'EN',
    stateLabel: 'Model',
    nextStageStub: 'Pending chronological execution (zero-hint isolation)',
    loadingManifest: 'Loading manifest.json and CNN weights…',
    loadError: 'Failed to load manifest.json or CNN weights.',
    htmlFallbackError: 'Weights file returned HTML instead of JSON (restart server or refresh).',
    retryLoad: 'Retry',
    inspect: {
      canvasTitle: 'Drawing canvas',
      canvasHint: 'Draw a single digit 0–9 (upright, narrow, squashed, slanted, or postal/dashed) or another shape to test Class 10.',
      scopeRule: 'Scope: single digits 0–9 (tilt up to ±58° in Model 1 Base CNN). Multi-digit numbers & drawings → Out of range.',
      clear: 'Clear',
      undo: 'Undo',
      redo: 'Redo',
      draw: 'Pencil',
      eraser: 'Eraser',
      invert: 'Invert',
      strokeWidth: 'Stroke width',
      pxUnit: 'px',
      networkInputTitle: 'Network input 64×64',
      networkInputEmpty: 'Empty input',
      minStrokeWarning: 'Stroke too small (noise gate)',
      polarityInvertedNote: 'Auto-inverted ground',
      bboxLabel: 'Crop box',
      comLabel: 'Center of mass',
      activePxLabel: 'Active pixels',
      resultTitle: 'CNN Prediction (11 classes)',
      singleAttemptNote: 'Digits 0–9 + Class 10 "Out of range" (outside single 0–9).',
      top1Label: 'Top-1 answer',
      oodLabel: 'Out of range',
      confidenceLabel: 'Probability',
      logitLabel: 'Logit',
      probsTitle: 'Class probabilities 0–9 + Out of range',
      probsHint: 'Click any bar to inspect head synapse contributions below.',
      drawPrompt: 'Draw a digit or shape on the canvas to run CNN inference.',
      whatNetworkSees: 'What the CNN sees',
      conv1MapsTitle: 'Conv1 spatial feature maps',
      hiddenGridTitle: 'Penultimate ReLU layer h',
      hiddenGridLegendPos: 'Solid fill: activation > 0',
      hiddenGridLegendZero: 'Outline: zero (inactive)',
      topContribTitle: 'Top-10 head contributions to',
      selectedClassPrefix: 'Class',
      colNeuron: 'Hidden',
      colActivation: 'h_j',
      colWeightW2: 'W_head',
      colContribution: 'h_j · W',
      saveSectionTitle: 'Save example for evaluation / repair set (64×64)',
      trueLabelPrompt: 'Select true label:',
      saveExample: 'Save example',
      savedCountLabel: 'Saved examples',
      copyJson: 'Copy JSON',
      copied: 'Copied',
      clearSaved: 'Clear list',
      savedEmpty: 'No saved examples yet. Draw on canvas, choose a label (0–9 or Out of range), and save.',
      predictedPrefix: 'Pred',
      truePrefix: 'True',
      mismatchLabel: 'Mismatch',
      removeSample: 'Remove',
      downloadJson: 'Download JSON',
      importJson: 'Load JSON',
      savedFeedback: 'Saved',
      confirmClearPrompt: 'Delete all?',
      confirmRemovePrompt: 'Delete?',
      confirmYes: 'Yes',
      confirmCancel: 'Cancel',
      importError: 'Could not parse JSON file',
      cursorBrush: 'Brush ○',
      cursorCross: 'Crosshair +',
      cursorToggleTitle: 'Switch between brush diameter circle and crosshair (CapsLock)',
      mismatchesCountLabel: 'Mismatches',
      browserProtectedNote: 'Browser DB: localStorage + IndexedDB',
      importSummaryPrefix: 'JSON verified',
      importAddedLabel: 'added',
      importAlreadyPresentLabel: 'all already in list',
      rulerFree: 'Free',
      rulerOrtho: 'Ruler ┼',
      rulerDiag: 'Diag ╱',
      diagAngleTitle: 'Diagonal guide angle',
      diagPreset45: '±45°',
      diagPreset60: '±60°',
      diagPreset72: '±72° (Postal)',
      diagPreset30: '±30°',
      diagPresetAll8: '45° / 90°',
      lineStyleSolid: 'Solid',
      lineStyleDashed: 'Dashed',
      inkBrightnessLabel: 'Ink',
      pinTemplate: 'Pin bg',
      resetToTemplate: 'To bg',
      clearTemplate: 'Unpin',
      templatePinnedHint: 'Bg pinned',
      previewModalTitle: 'Sample Inspector (64×64 CNN Input)',
      savedModelPredLabel: 'Saved prediction',
      currentModelPredLabel: 'Current model',
      clickToEnlargeHint: 'Click any card to enlarge & inspect',
      prevSample: 'Prev',
      nextSample: 'Next',
      dashDensityLabel: 'Dash step',
      responseModeCnn: 'Active CNN',
      responseModeLlm: 'Gemini 4 Hydrogen',
      responseModeBadgeOoc: 'Unranked · 2nd opinion',
      askGeminiBtn: 'Ask Gemini 4 Hydrogen',
      askingGeminiBtn: 'Querying Gemini 4 Hydrogen…',
      geminiPromptHint: 'Send the exact 64×64 input image to Gemini 4 Hydrogen to get 11-class % probabilities and reasoning.',
      geminiReasoningLabel: 'Gemini 4 Hydrogen opinion',
      geminiCostMeta: 'Latency & tokens',
      geminiCompareCnn: 'Active CNN',
      geminiOutdatedNote: 'Canvas changed — query again to refresh Gemini opinion.',
      geminiCornerBtn: 'Ask Gemini · unranked',
      geminiChatTitle: 'Gemini (outside experiment)',
      geminiEmptyChat: 'Draw a digit on the canvas and click below to get a 2nd opinion (11-class % + reasoning) without altering the CNN experiment.',
      geminiSendCurrent: 'Send current 64×64',
      geminiClearChat: 'Clear',
      geminiHtmlError: 'API returned an HTML page instead of JSON (restart/refresh the dev app URL or redeploy the full-stack server).',
      geminiProbsToggle: '11-class % breakdown',
      geminiUserSentLabel: '64×64 input',
      geminiTimeoutError: 'Gemini API timed out (>34 s). Please try again in a moment.',
      geminiModelHydrogen: 'Gemini 4 Hydrogen',
      geminiModelFlashLite: '3.1 Flash Lite',
      geminiSwitchToLiteBtn: 'Ask 3.1 Flash Lite instead',
      geminiRetryBtn: 'Retry',
      geminiDragHint: 'Drag header to move window',
      geminiResetPos: 'Center window',
      diagDragCanvasHint: 'Drag on canvas to rotate grid · release to lock',
      diagDualAxisLabel: '± Both axes',
      diagDoneBtn: 'Lock',
      diagPostalLabel: 'Postal',
      rightTabProbs: 'Probabilities 0–10',
      rightTabCollect: 'Quick Collect',
      saveAndNextTemplate: 'Save + To bg',
      saveAndClearCanvas: 'Save + Clear',
      collectBlock1Short: 'B1 · Std',
      collectBlock1Title: 'Block 1 · Standard dashed bg',
      collectBlock1Hint: 'Pin a crisp dashed frame (100% ink, ruler). Start with Out-of-range, then 0–9 × 3.',
      collectBlock2Short: 'B2 · Faint',
      collectBlock2Title: 'Block 2 · Semi-transparent other dash',
      collectBlock2Hint: 'Use 55%/25% ink & a different dash step, pin new bg, start with Out-of-range, then 0–9 × 3.',
      collectBlock3Short: 'B3 · Hand',
      collectBlock3Title: 'Block 3 · Hand-drawn dashed bg',
      collectBlock3Hint: 'Draw/pin a freehand dashed frame with organic spacing/tilt. Start with Out-of-range, then 0–9 × 3.',
      collectBlock4Short: 'B4 · No bg',
      collectBlock4Title: 'Block 4 · Bare postal digits (no bg)',
      collectBlock4Hint: 'Unpin bg & draw bare angular postal digits 0–9 (3 variants each) along diagonal guide.',
      collectCurrentTarget: 'Current slot',
      collectVariantOf: 'var.',
      collectNotDigitRow: 'Not a digit',
      collectDigitPrefix: 'Digit',
      collectSaveOnly: 'Keep canvas',
      collectResetPlan: 'Reset table',
      collectResetPlanConfirm: 'Reset checks?',
      collectInspectDone: 'Inspect 64×64',
      collectUnpinForBlock4: 'Unpin & clear',
      collectBlock4PinWarning: 'Background is still pinned — unpin to draw bare digits.',
      collectAllDoneBanner: 'All 123 table slots collected!',
      sendToProjectBtn: 'Send to project',
      sendingToProjectBtn: 'Sending…',
      sentToProjectPrefix: 'In project (data/repair_set_R.json)',
      sentToProjectErr: 'Failed to save dataset on server',
    },
    weights: {
      w2Title: 'Classification head W_head (11 classes × hidden)',
      w2Subtitle: 'Rendered directly from the active model float32 head weights.',
      filterAllClasses: 'All classes',
      filterClassPrefix: 'Class',
      oodClassShort: 'Out (10)',
      sortByOrder: 'Index order',
      sortByAbsWeight: 'Sort by |W|',
      signLegendPos: 'Solid fill: W > 0',
      signLegendNeg: 'Hatched: W < 0',
      signLegendChanged: 'Red frame: modified synapse (dW ≠ 0)',
      colSynapse: 'Synapse',
      colClass: 'Class',
      colNeuron: 'Hidden',
      colW2: 'W_head',
      colW0: 'W0',
      colDW: 'dW',
      convTitle: 'Conv1 edge & stroke filters',
      convSubtitle: 'Click any Conv1 filter to enlarge its 3×3 kernel, or inspect W_head profiles.',
      filterDialogTitle: 'Conv1 Spatial Kernel',
      biasLabel: 'Bias',
      normLabel: 'L2 norm',
      minMaxLabel: 'Min / Max',
      outgoingWeightsLabel: 'Kernel 3×3 weights',
      close: 'Close',
    },
    model: {
      title: 'Model Card (64×64 CNN · v4.0)',
      subtitle: 'All 7 models are live & SHA-256 verified (Stage A 0-SGD: 1. Base CNN, 2. Gemini 4 Hydrogen, 3. Interactive R1, 4. Interactive R2+, 5. CWSR; Stage B: 6. +16 Growth, 7. SGD Fine-Tune).',
      roleHeading: 'Selected Model Role',
      baseRoleTitle: 'Starting Point · Base CNN (Model 1)',
      baseRoleDesc: 'Initial multi-domain baseline trained on upright, narrow, squashed, thick/thin, European-1 slanted digits (±58°) and Class 10 Out-of-Range inputs. Models 2–7 compare autonomous Gemini 4 Hydrogen, Interactive Round 1 & Round 2+, CWSR, +N Growth, and Full SGD atop this checkpoint.',
      derivedRoleTitle: 'Modified / Extended Model atop Model 1',
      derivedRoleDesc: 'Built directly atop Base CNN (Model 1) while tracking modified weights and preserving existing domains.',
      changedWeightsLabel: 'Modified weights vs Model 1',
      hiddenLayerLabel: 'Hidden ReLU width',
      scopeRuleLabel: 'Domain Scope',
      scopeRuleText: 'Single digits 0–9 (upright, narrow, squashed, slanted ±58°). Multi-digit numbers, flowers, and scribbles route to Class 10 (Out of range). Dashed postal-index digits from Repair Set R (R_train = 82, held-out R_test = 48) test Stage A & Stage B repair.',
      domainMetricsHeading: 'Multi-Domain Accuracies (Measured)',
      domainClean: 'Clean MNIST',
      domainNarrow: 'Narrow',
      domainSquashed: 'Squashed',
      domainRot45: 'Diagonal (±58°)',
      domainThick: 'Thick strokes',
      domainBlindOod: 'Blind Out-of-Range rej.',
      datasetHeading: 'Dataset & Preprocessing',
      sourceLabel: 'Canonical URL',
      citationLabel: 'Citation',
      splitsLabel: 'Splits (train / val / test)',
      archHeading: 'Architecture',
      archValueLabel: 'Topology',
      paramsLabel: 'Total parameters',
      breakdownLabel: 'Layer breakdown',
      recipeHeading: 'Training Recipe (Base CNN)',
      optimizerLabel: 'Optimizer & LR',
      seedLabel: 'Fixed seed',
      epochsLabel: 'Epochs (best / max)',
      augmentationLabel: 'Augmentation',
      metricsHeading: 'Clean MNIST Test Accuracy',
      testAccLabel: 'MNIST test accuracy',
      wilsonLabel: '95% Wilson CI',
      valAccLabel: 'Validation accuracy',
      testLossLabel: 'Test cross-entropy loss',
      costHeading: 'Compute & Memory Cost',
      trainTimeLabel: 'Wall time',
      hardwareLabel: 'Runtime & hardware',
      trainFlopsLabel: 'Training FLOPs est.',
      inferFlopsLabel: 'FLOPs per sample',
      peakMemLabel: 'Peak RSS memory',
      confusionHeading: 'Test Confusion Matrix (n = 10,000, 11 classes)',
      confusionSubtitle: 'Rows = true digit (0–9), columns = predicted class (0–9 + Class 10 Out of range).',
      trueAxis: 'True',
      predAxis: 'Pred',
      hashesHeading: 'Dataset & Weight File SHA-256 Hashes',
      fileCol: 'Artifact',
      sizeCol: 'Size',
      shaCol: 'SHA-256',
      scriptsHeading: 'Reproducibility Scripts',
      repairRHeading: 'Repair Set R (Held-out Postal-Index Benchmark)',
      repairRTestLabel: 'Held-out R_test accuracy',
      repairRTrainLabel: 'R_train fit accuracy',
    },
    experiment: {
      title: 'Benchmarks (Weight Space v4.0): Repair Set R & Base Domains',
      subtitle: 'Complete two-stage 7-model benchmark (Stage A 0-SGD: 1→5; Stage B: 6. +16 Growth, 7. Full SGD) evaluated identically on strictly held-out R_test (n = 48), MNIST (n = 10,000), and Blind OOD.',
      loadingResults: 'Loading Weight Space v4.0 benchmark results…',
      goalLabel: 'Experimental Protocol (v4.1.0 · Stage A (1–5) & Stage B (6–7) Complete · 7/7 Live)',
      goalText:
        'Model 1 (Base CNN, 77,611 params) is benchmarked on the 130-sample adversarial postal-index Repair Set R (R_train = 82, strictly held-out R_test = 48). Stage A (0 SGD, 0 R_test leakage) achieved 68.8% R_test via Interactive Round 2+ (Slot 4) and 50.0% / 85.7% Blind OOD in 0.05s via CWSR (Slot 5). Stage B baselines quantify the frozen-feature & gradient ceilings: Slot 6 (+16 Growth, 12,480 params) reaches 75.0% R_test and 87.2% Blind OOD (6.2s), while Slot 7 (Full SGD, 68,971 modified weights, 62.9s) reaches 83.3% R_test at 81.6% Blind OOD.',
      filterAll: 'All Sections',
      filterRef: '1. Multi-Domain Base CNN',
      filterOod: '2. Class-10 Out of Range',
      kpiRefTitle: 'Model 1 Base CNN (clean / narrow / ±45°)',
      kpiSquashShearTitle: 'Naive → Model 1 Base (squashed / shear)',
      kpiOodTitle: 'Class-10 Out of Range (blind OOD)',
      kpiSeriesTitle: 'Active Experiment Slots',
      kpiSeriesSub: 'Stage A (1–5) + Stage B (6–7) complete (7/7 live)',
      visualTitle: 'Model 1 Base CNN vs Naive Control (v2) (%)',
      visualSubtitle: 'Measured accuracy across core digit geometries and blind Out-of-Range rejection.',
      refSectionTitle: '1 · Model 1 (Base CNN) vs Naive Control across Base Domains (n = 10,000 each)',
      refSectionSubtitle: 'McNemar exact p-value quantifies statistically paired improvement from multi-domain training.',
      familyCol: 'Domain',
      naiveCol: 'Naive (v2)',
      refAccCol: 'Model 1 Base',
      wilsonCol: '95% Wilson CI (Base)',
      flipsCol: 'Flips (+ / -)',
      mcnemarCol: 'McNemar p',
      oodSectionTitle: '2 · Class 10 "Out of range": Scribbles, Blind Spirographs, Noise & Fashion-MNIST',
      oodSectionSubtitle: 'Top-1 Class-10 rejection rate measures immediate UI routing outside single digits 0–9.',
      detectorCol: 'Detector',
      batchTitle: 'Verify custom JSON drawing set (64×64 or 28×28)',
      batchSubtitle: 'Upload a JSON set ({ samples: [{ input64x64 | input28x28, trueLabel }] }) to benchmark active v4.0 models.',
      uploadJson: 'Load JSON file',
      batchEmpty: 'No custom drawing file loaded yet.',
      batchError: 'Invalid JSON format. Expected { samples: [{ input64x64 (or input28x28), trueLabel }] }.',
      slotsTitle: 'Weight Space v4.0 Model Registry (7 Slots)',
      slotCol: 'Model',
      classCol: 'Method',
      statusCol: 'Status',
      changedWeightsCol: 'Modified w.',
      testAccCol: 'MNIST test acc.',
      availableText: 'Live',
      pendingText: 'Planned',
      classFilterRef: '1 · Starting Multi-Domain Base',
      classFilterExpert: '2 · Autonomous Gemini 4 Hydrogen Weight Edit (Zero-SGD)',
      classFilterInteractive: '3–4 · Interactive Gemini 4 Hydrogen Weight Edit (Zero-SGD)',
      classFilterCwsr: '5 · Closed-Form Weight Repair CWSR (Zero-SGD)',
      classFilterExpandOod: '6 · Structural Growth (+N) / Frozen Base',
      classFilterClassic: '7 · Full Fine-Tune (SGD / Adam)',
      filterRepairR: '0. Repair Set R (7 Models)',
      repairRTitle: '0 · Repair Set R: Strictly Held-Out Postal-Index Evaluation',
      repairRSubtitle: 'Strict chronology: Stage A (0 SGD: 1. Base CNN → 2. Gemini 4 Hydrogen → 3. Interactive R1 → 4. Interactive R2+ → 5. CWSR) sealed prior to Stage B (6. +16 Growth → 7. Full SGD). Zero R_test leakage.',
      rTestCol: 'R_test',
      rTrainCol: 'R_train',
      rBlocksCol: 'b1 / b2 / b3 / b4',
      blindOodCol: 'Blind OOD',
      timeCol: 'Time',
      llmNotePrefix: 'Direct LLM log',
      llmInteractiveNotePrefix: 'Interactive Slot 3 log',
      llmInteractivePlusNotePrefix: 'Interactive Slot 4+ log',
      stageBPendingNote: 'Stage B — awaiting Stage A completion',
      stageAInteractivePendingNote: 'Stage A2 — interactive Gemini 4 Hydrogen (0 SGD, before CWSR)',
      stageACwsrDeferredNote: 'Stage A3 — deferred until after Slot 4 so closed-form CWSR gives zero hints to dialogue',
      gradientFreeBadge: '0 SGD · 0 gradient hints',
      histTitle: 'Weight-Space v4.0 · Experiment Progression Histogram (1 → 7)',
      histSubtitle: 'All 7 live slots compared on R_test (n=48), MNIST 10k, and Blind OOD: Interactive 4+ leads zero-SGD Stage A (68.8% R_test), CWSR 5 holds 85.7% Blind OOD in 0.05s, +16 Growth hits 75.0% / 87.2% OOD, and Full SGD sets the 83.3% R_test ceiling.',
      histModeOverview: '3 Core Metrics',
      histModeBreakdown: '48 R_test Samples',
      histModeBlocks: 'Blocks b1–b4',
      histRTestLabel: 'R_test (Postal R)',
      histMnistLabel: 'MNIST 10k',
      histBlindOodLabel: 'Blind OOD',
      histFixedLabel: 'Fixed vs Base',
      histKeptLabel: 'Kept correct',
      histBrokenLabel: 'Broken vs Base',
      histErrorLabel: 'Remaining error',
      histQueuedBadge: 'Stage B · Complete',
      histQueuedDesc: 'Live',
      histInteractiveQueuedBadge: 'Stage A2 · Complete',
      histInteractiveQueuedDesc: 'Live',
      histCwsrQueuedBadge: 'Stage A3 · Complete',
      histCwsrQueuedDesc: 'Live',
      histLeaderBadge: 'Overall',
      histOverallLeaderFull: 'Overall Block Leader',
      histWeightSpaceLeaderBadge: '0-SGD Leader',
      histWeightSpaceLeaderFull: 'Weight-Space Leader (0 SGD)',
      histModifiedLabel: 'w_mod',
      histDeltaVsBase: 'vs Base',
      histTakeawaySolvedLabel: 'Zero-SGD Slot 4+ (68.8%, 117 w.) approaches +16 Growth (75.0%, 12.5k w.) & SGD (83.3%, 69k w.)',
      histTakeawaySolvedBody: 'All interventions crush Base (10.4%): zero-SGD Interactive 4+ reaches 68.8% (+28/-0, p=7.45e-9) and CWSR hits 50.0% (+19/-0) in 0.05s; Stage B +16 Growth adds 12,480 weights for 75.0% (36/48), while Full SGD modifies 68,971 weights for 83.3% (40/48).',
      histTakeawayMnistLabel: 'Clean MNIST 10k & ±45° geometry preserved best without backbone unfreezing',
      histTakeawayMnistBody: 'Stage A (95.87%–97.39%) and frozen-base +16 Growth (96.93% MNIST, 91.98% ±45°) retain geometric invariance, whereas unfreezing Conv1–Conv3 under Full SGD (97.01% MNIST) drops ±45° accuracy to 87.05% and churns +134/-104 predictions.',
      histTakeawayTradeoffLabel: 'CWSR (85.7%) & +16 Growth (87.2%) beat Full SGD (81.6%) on Blind OOD preservation',
      histTakeawayTradeoffBody: 'Null-space CWSR (ratio=0.7, r_prin=3/96) and frozen-base +16 Growth keep Blind OOD near Base (88.8%), whereas full-network SGD slips to 81.6% Blind OOD and Interactive 4+ trades OOD (65.8%) for 68.8% R_test across the fixed W_head boundary.',
    },
    about: {
      title: 'About & Reproducible Methodology',
      subtitle: 'Complete scientific specification of Unseen Engine × ATDIGIT 64×64 Weight-Space Lab (v4.0) for peer review and replication.',
      overviewHeading: 'Research Synthesis (UNSEEN ENGINE × ATDIGIT Research Lab)',
      overviewText: 'Independent study by Andrew Turtsevych (Andrii G. Turtsevych, ORCID 0009-0006-3537-2332) pairing UNSEEN ENGINE—our deep-tech startup and NVIDIA Inception Program member building synthetic world-model data and Monte Carlo tail-risk verification (SMaR, sCVaR) for Level 4/5 autonomous vehicles (unseenengine.tech, cwsr.unseenengine.tech)—with ATDIGIT, our research laboratory and 30,000-member AI community behind this open 64×64 handwritten benchmark & Repair Set R (atdigit.tech). Rooted in analytical CWSR theory (Turtsevych, 2026) and 1995/1997 condensed-matter inverse defect models (Barabash, Sidorenko, Turtsevich), this stand tests whether neural edge-case failures can be programmed directly in weight space at 0 SGD epochs with full SHA-256 reproducibility.',
      ecosystemUnseenTitle: 'UNSEEN ENGINE — Autonomous Driving & Physical AI Startup (NVIDIA Inception)',
      ecosystemUnseenDesc: 'Deep-tech startup directed by Andrew Turtsevych building procedural synthetic environments, Counterfactual Weight-Space Repair (CWSR), and tail-risk metrics (SMaR, sCVaR) for L4/L5 autonomous vehicles (unseenengine.tech · cwsr.unseenengine.tech).',
      ecosystemAtdigitTitle: 'ATDIGIT — Research Laboratory & 30k AI Community',
      ecosystemAtdigitDesc: 'Our independent research laboratory and open AI engineering hub (atdigit.tech · @ATDIGIT) hosting the 64×64 CNN testbed and human adversarial Repair Set R (n=130).',
      unseenWebsiteLabel: 'UNSEEN ENGINE — unseenengine.tech',
      cwsrWebsiteLabel: 'CWSR Benchmark — cwsr.unseenengine.tech',
      paperBlueprintHeading: 'Grant- & Paper-Ready Reproducible Specification',
      paperBlueprintSubtitle: 'Verbatim scientific blueprint: thesis, zero-SGD compute economy, glass-box human+LLM synapse discovery, CNN architecture, base recipe, anti-leakage barriers, and Conv separability limits.',
      paperCards: [
        {
          tag: '01 · GOAL & GRANT RELEVANCE',
          title: 'Goal, Zero-SGD Economy & Verifiable Safety',
          bullets: [
            'Prove on strictly held-out adversarial data (Repair Set R_test, n=48) that real-world distribution failures can be repaired directly in trained weight space (0 backpropagation/SGD epochs), cutting repair compute by orders of magnitude while preserving clean MNIST 10k accuracy.',
            'Bridge Turtsevych (2026) CWSR theory—linking neural null-space repair to 1995/1997 condensed-matter inverse defect projections—into an independently reproducible 64×64 vision benchmark suitable for peer review and academic/deep-tech grant evaluation.',
          ],
        },
        {
          tag: '02 · GLASS-BOX LOGIC & NEW DISCOVERIES',
          title: 'Human + LLM Weight-Space Discovery & Analytical Rules',
          bullets: [
            'Diagnostic finding: Base CNN fails on Repair Set R (10.4%) primarily because dashed index frames trigger Class 10 ("Out of range") and false Class-8 attractors in W_head—even though Conv1–Conv3 already extract digit strokes.',
            'Glass-box synergy: inspecting synapses interactively uncovers concrete analytical failure modes (e.g., negative w0[65]=-0.37 & w0[60]=-0.33 crushing thick "0" in boxes) and establishes exact upstream Conv1–Conv3 resolution bounds where 3–4px strokes inside bright 100% dashed grids collapse into OOD clusters.',
          ],
        },
        {
          tag: '03 · WHY THIS CNN ARCHITECTURE',
          title: 'Why 64×64 Depthwise-Separable CNN (77,611 Params)',
          bullets: [
            'Topology: Input 64×64×1 → Conv1 (1→16, 3×3 s2, Pool 2×2) → DW/PW Conv2 (16→32, Pool 2×2) → DW/PW Conv3 (32→48, Pool 4×4) → Flatten 768 → FC1 (768→96, ReLU) → Linear W_head (96→11).',
            'Why selected: 64×64 preserves dashed spacing lost at 28×28 (note: 280→44×44 preprocessing also turns 3–4px brush strokes into ~0.65–0.85px sub-pixel traces, explaining minor ±1px COM jitter sensitivity); depthwise-separable blocks run client-side Float32 inference (~1.47M FLOPs/sample); and 96 ReLU neurons keep W_head (1,056 synapses) fully auditable.',
          ],
        },
        {
          tag: '04 · BASE CNN CREATION',
          title: 'How Model 1 (Base CNN) Was Created',
          bullets: [
            'Trained from fixed seed=42 using Adam (lr schedule 0.002→0.0002, batch 64, wd 1e-4) with 55,000 multi-domain MNIST digits + 12,000 canvas-matched OOD scribbles/noise regenerated fresh every epoch.',
            'Covers upright, narrow, squashed, thick/thin strokes, shear, dotted 0s, European slanted 1s, rotations up to ±58°, plus explicit Class-10 OOD. Best checkpoint achieves 96.71% clean MNIST test and 88.8% blind OOD rejection.',
          ],
        },
        {
          tag: '05 · TESTING & STATISTICS',
          title: 'How We Verify (Zero Leakage Evaluation Grid)',
          bullets: [
            '130 adversarial samples collected on the live canvas (b1 sharp dashed frames, b2 faint dashes, b3 hand-drawn boxes, b4 bare angular digits) split deterministically by chronological order: variants 1–2 → R_train (n=82); variants 3+ → strictly held-out R_test (n=48).',
            'Every model is audited identically on R_test (b1–b4 breakdown, 95% Wilson CI, paired McNemar exact p-value & +fixed/-broken vs Base), clean MNIST (10k), 4 affine domains (4×10k), and 2 blind OOD generators (1k blind scribbles + 1k noise).',
          ],
        },
        {
          tag: '06 · PURITY & REPRODUCIBILITY',
          title: '4 Anti-Leakage Barriers & Deterministic Replication',
          bullets: [
            'Strict chronology: (1) R_test never enters prompts, CWSR/+N/SGD CV, or training; (2) Stage A uses 0 SGD & 0 gradient hints; (3) Slots 3–4 sealed BEFORE CWSR (Slot 5) ran; (4) Stage B (+16 Growth, SGD) executed strictly AFTER Stage A completed.',
            'Full reproducibility: locked PRNG seeds (split seed=42, aug 31000+ep·997, OOD 81000+ep·1301, blind test 99911), client Float32 execution, live SHA-256 verification on all 7 JSON weight files, FLOPs counters, and custom JSON batch benchmarking.',
          ],
        },
      ],
      methodologyHeading: 'Chronological Execution Sequence (7 Experiments)',
      methodologySubtitle: 'Strict two-stage chronological lock: Stage A (Models 1→2→3→4→5, zero SGD) completed and SHA-256 stamped strictly BEFORE Stage B (Models 6→7).',
      methodologySteps: [
        {
          step: '01 · Frozen Base (Slot 1 · Live)',
          title: '1. Base CNN (77,611 params, seed = 42, 0 edits)',
          body: 'Capable 11-class baseline trained across clean and distorted digits (±58°) plus Class-10 scribbles. Scores 96.71% on MNIST test and 88.8% on blind OOD, yet drops to 10.4% (5/48) on held-out R_test because dashed index frames trigger false Class-10 rejections.',
        },
        {
          step: '02 · Autonomous Zero-SGD Edit (Slot 2 · Live)',
          title: '2. Gemini 4 Hydrogen Weight Edit (78 edited W_head synapses, 0 SGD)',
          body: 'Executed autonomously from forward-pass R_train activation contrasts vs nominal replay (no loss gradients, no R_test). Raises held-out R_test from 10.4% to 56.3% (27/48, +23/-1, p=2.98e-6) and improves MNIST 10k to 97.39%, at the cost of blind OOD slipping to 52.9%.',
        },
        {
          step: '03 · Interactive Zero-SGD Round 1 (Slot 3 · Preserved Untouched)',
          title: '3. Interactive Gemini 4 Hydrogen (Round 1: +30 edits atop Slot 2, 97 total, 0 SGD)',
          body: 'Preserved untouched for exact round-over-round audit. Round 1 collaborative synapse editing raised R_test to 60.4% (29/48, +25/-1, p=8.05e-7), retained 96.29% MNIST, lifted Blind OOD to 57.7% (+4.8 pp; Replay OOD 83.1%), fixed thick dashed "0", letter "P" OOD, and thin bare "3", and documented the Conv1–Conv3 sub-pixel resolution boundary.',
        },
        {
          step: '04 · Interactive Zero-SGD Round 2+ (Slot 4 · New Leader Live)',
          title: '4. Interactive Gemini 4 Hydrogen+ (Round 2+: +24 edits atop Slot 3, 117 total, 0 SGD)',
          body: 'Constructed strictly BEFORE CWSR & SGD by auditing new live screenshots: removed Class-0 dominance on j62/j65/j17, rescued bare angular & boxy "6" via j65/j84, boosted OOD detectors j15/j75/j87 while barring false w7[61]+, and raised R_train 48.8% → 76.8% (63/82) and held-out R_test 60.4% → 68.8% (33/48, +28/-0, p=7.45e-9; b1 91%, b3 67%, b4 69%), with 96.29% MNIST and Blind OOD surging to 65.8% (+8.1 pp).',
        },
        {
          step: '05 · Closed-Form Null-Space Math (Slot 5 · Live)',
          title: '5. CWSR Weight Repair (420 W_head edits, P_⊥ r_prin=3/96, 0 SGD, 0.05s)',
          body: 'Executed strictly AFTER Slot 4 sealed: 2-fold CV on R_train (n=82) + val5k selected ratio=0.7, gamma=150, boost=4.0 (0 R_test leakage). Achieves 50.0% on R_test (24/48, +19/-0, p=3.81e-6; b4 62%) and preserves 95.87% MNIST and 85.7% Blind OOD (98.0% Noise OOD) in 52 ms.',
        },
        {
          step: '06–07 · Stage B Reference Ceilings (Slots 6 & 7 · Live)',
          title: '6. Frozen-Base +16 Structural Growth → 7. Full Gradient Fine-Tuning (SGD/Adam)',
          body: 'Executed strictly AFTER Stage A sealed: 2-fold CV on R_train + val5k selected k=+16 (lr=0.005, 35 ep, 6.2s) reaching 75.0% R_test (36/48, p=7.92e-9), 96.93% MNIST, and 87.2% Blind OOD with 12,480 changed weights; Slot 7 (lr=0.001, 10 ep, 62.9s, 68,971 modified weights) sets the 83.3% R_test ceiling (40/48, p=2.84e-9) & 97.01% MNIST while dropping Blind OOD to 81.6% and Rot±45° to 87.05%.',
        },
      ],
      rulesHeading: 'Recognition Rules & Class Scope',
      ruleDigitsTitle: 'Single Digits 0–9',
      ruleDigitsDesc: 'The network classifies one isolated digit per canvas frame, including thin, thick, narrow, vertically squashed strokes, dotted zeros, and European slanted "1"s.',
      ruleTiltTitle: 'Base Scope & Repair Set R Targets',
      ruleTiltDesc: 'Model 1 (Base CNN) handles rotations within ±58° and standard handwriting out of the box, while Models 2–5 (Stage A) and Models 6–7 (Stage B) target Repair Set R (held-out R_test = 48).',
      ruleOutTitle: 'Class 10 · Out of range',
      ruleOutDesc: 'Two-digit numbers (like "10"), geometric shapes, flowers, letters, and random scribbles belong outside single digits 0–9 and are routed to Class 10 ("Out of range").',
      siteMapHeading: 'Site Navigation (6 Sections)',
      tabInspectDesc: 'Interactive 64×64 canvas (Clear, Redo, Undo, Invert, Eraser, Pencil) with real-time 11-class softmax, Conv1 maps, ReLU grid, synapse explanations, and local saved examples with JSON export.',
      tabWeightsDesc: 'Direct inspector of every float32 weight in the active model classification head W_head (11 × hidden) and all 16 Conv1 3×3 kernels.',
      tabModelDesc: 'Dynamic passport for the selected model: parameter count, hidden layer width, per-domain accuracies, confusion matrix, and SHA-256 verification.',
      tabExperimentDesc: 'Signature vertical progression histograms & benchmarks on Repair Set R (R_test n = 48), Base CNN vs Naive control, Class-10 OOD stats, custom JSON batch evaluator, and the 7-slot registry.',
      tabPaperDesc: 'Live scientific manuscript draft (Zenodo / arXiv style) with dynamic 7-model tables, LaTeX (.tex) & Markdown export, mechanistic discoveries, boundary analysis, and SHA-256 registry.',
      tabAboutDesc: 'This guide: UNSEEN ENGINE × ATDIGIT Research Lab context, Independent Researcher specification, full paper/grant methodology blueprint, 7-experiment chronology, site map, and links.',
      modelsHeading: 'Top Bar Model Slots (1–7)',
      modelsSubtitle: 'Both Stage A (Slots 1–5) & Stage B (6. +16 Growth, 7. SGD Fine-Tune) are complete & SHA-256 verified (7/7 live).',
      linksHeading: 'Ecosystem & Author Links',
      websiteLabel: 'ATDIGIT Lab — atdigit.tech',
      youtubeLabel: 'ATDIGIT Community (@ATDIGIT)',
    },
  },
  ru: {
    brandTitle: 'UNSEEN ENGINE · ПРОСТРАНСТВО ВЕСОВ',
    appVersion: 'v4.1.0',
    nav: {
      inspect: 'Проверка',
      weights: 'Веса',
      model: 'Карточка модели',
      experiment: 'Бенчмарки',
      paper: 'Статья',
      about: 'О проекте',
    },
    theme: {
      light: 'Светлая',
      dark: 'Тёмная',
      toggleLabel: 'Тема',
    },
    langButtonLabel: 'RU',
    stateLabel: 'Модель',
    nextStageStub: 'Ожидает очереди хронологически (изоляция от подсказок)',
    loadingManifest: 'Загружаю manifest.json и веса CNN…',
    loadError: 'Не удалось загрузить manifest.json или файл весов CNN.',
    htmlFallbackError: 'Вместо JSON весов сервер вернул HTML (обнови страницу или перезапусти сервер).',
    retryLoad: 'Повторить',
    inspect: {
      canvasTitle: 'Холст рисования',
      canvasHint: 'Нарисуй одну цифру 0–9 (прямую, узкую, сплюснутую, под углом или пунктирную/индексную) либо фигуру для класса 10.',
      scopeRule: 'Правило: одиночные цифры 0–9 (наклон до ±58° в Модели 1 Базовая CNN). Двузначные числа и рисунки → «Вне класса».',
      clear: 'Очистить',
      undo: 'Отмена',
      redo: 'Повтор',
      draw: 'Карандаш',
      eraser: 'Резинка',
      invert: 'Инверсия',
      strokeWidth: 'Толщина штриха',
      pxUnit: 'пикс.',
      networkInputTitle: 'Вход сети 64×64',
      networkInputEmpty: 'Пустой вход',
      minStrokeWarning: 'Штрих слишком мал (фильтр шума)',
      polarityInvertedNote: 'Фон инвертирован',
      bboxLabel: 'Рамка',
      comLabel: 'Центр масс',
      activePxLabel: 'Активных пикс.',
      resultTitle: 'Ответ CNN (11 классов)',
      singleAttemptNote: 'Цифры 0–9 + класс 10 «Вне класса» (всё, что не одиночная цифра).',
      top1Label: 'Top-1 ответ',
      oodLabel: 'Вне класса',
      confidenceLabel: 'Вероятность',
      logitLabel: 'Логит',
      probsTitle: 'Вероятности классов 0–9 + Вне класса',
      probsHint: 'Нажми на любой класс, чтобы увидеть вклады синапсов головы ниже.',
      drawPrompt: 'Нарисуй цифру или фигуру на холсте, чтобы запустить CNN.',
      whatNetworkSees: 'Что видит свёрточная сеть',
      conv1MapsTitle: 'Карты признаков Conv1',
      hiddenGridTitle: 'Предвыходной слой ReLU h',
      hiddenGridLegendPos: 'Заливка: активация > 0',
      hiddenGridLegendZero: 'Контур: ноль (неактивен)',
      topContribTitle: '10 наибольших вкладов головы в класс',
      selectedClassPrefix: 'Класс',
      colNeuron: 'Нейрон',
      colActivation: 'h_j',
      colWeightW2: 'W_head',
      colContribution: 'h_j · W',
      saveSectionTitle: 'Сохранить пример для проверки / дообучения (64×64)',
      trueLabelPrompt: 'Укажи истинную метку:',
      saveExample: 'Сохранить пример',
      savedCountLabel: 'Сохранено примеров',
      copyJson: 'Скопировать JSON',
      copied: 'Скопировано',
      clearSaved: 'Очистить список',
      savedEmpty: 'Сохранённых примеров пока нет. Нарисуй фигуру, выбери метку (0–9 или Вне класса) и сохрани.',
      predictedPrefix: 'Сеть',
      truePrefix: 'Метка',
      mismatchLabel: 'Ошибка',
      removeSample: 'Удалить',
      downloadJson: 'Скачать JSON',
      importJson: 'Загрузить JSON',
      savedFeedback: 'Сохранено',
      confirmClearPrompt: 'Удалить все?',
      confirmRemovePrompt: 'Удалить?',
      confirmYes: 'Да',
      confirmCancel: 'Отмена',
      importError: 'Не удалось прочитать JSON-файл',
      cursorBrush: 'Кисть ○',
      cursorCross: 'Крестик +',
      cursorToggleTitle: 'Переключить кружок диаметра кисти и крестик (CapsLock)',
      mismatchesCountLabel: 'Ошибок',
      browserProtectedNote: 'БД браузера: localStorage + IndexedDB',
      importSummaryPrefix: 'JSON проверен',
      importAddedLabel: 'добавлено',
      importAlreadyPresentLabel: 'все уже в списке',
      rulerFree: 'Свободно',
      rulerOrtho: 'Линейка ┼',
      rulerDiag: 'Диаг. ╱',
      diagAngleTitle: 'Угол диагональной линейки',
      diagPreset45: '±45°',
      diagPreset60: '±60°',
      diagPreset72: '±72° (индекс)',
      diagPreset30: '±30°',
      diagPresetAll8: '45° / 90°',
      lineStyleSolid: 'Сплошной',
      lineStyleDashed: 'Пунктир',
      inkBrightnessLabel: 'Яркость',
      pinTemplate: 'Закрепить фон',
      resetToTemplate: 'К фону',
      clearTemplate: 'Снять фон',
      templatePinnedHint: 'Фон закреплён',
      previewModalTitle: 'Просмотр примера (вход CNN 64×64)',
      savedModelPredLabel: 'При сохранении',
      currentModelPredLabel: 'Текущая модель',
      clickToEnlargeHint: 'Нажми на пример, чтобы увеличить',
      prevSample: 'Назад',
      nextSample: 'Вперёд',
      dashDensityLabel: 'Шаг пунктира',
      responseModeCnn: 'Активная CNN',
      responseModeLlm: 'Gemini 4 Hydrogen',
      responseModeBadgeOoc: 'Вне конкурса · мнение',
      askGeminiBtn: 'Спросить Gemini 4 Hydrogen',
      askingGeminiBtn: 'Опрашиваю Gemini 4 Hydrogen…',
      geminiPromptHint: 'Отправить точный вход 64×64 в Gemini 4 Hydrogen: вернёт вероятности в % по 11 классам и пояснение.',
      geminiReasoningLabel: 'Мнение Gemini 4 Hydrogen',
      geminiCostMeta: 'Задержка и токены',
      geminiCompareCnn: 'Активная CNN',
      geminiOutdatedNote: 'Рисунок изменился — нажми снова, чтобы обновить мнение Gemini.',
      geminiCornerBtn: 'Спросить Gemini · вне конкурса',
      geminiChatTitle: 'Чат с Gemini (вне конкурса)',
      geminiEmptyChat: 'Нарисуй цифру на холсте и нажми кнопку ниже — выбранная модель Gemini даст второе мнение в % по 11 классам и объяснение вне основного эксперимента.',
      geminiSendCurrent: 'Отправить текущий 64×64',
      geminiClearChat: 'Очистить',
      geminiHtmlError: 'Сервер вернул HTML вместо JSON (обнови страницу dev-сервера; на статической ссылке Shared API бэкенд не запущен без повторного деплоя).',
      geminiProbsToggle: 'Вероятности по 11 классам (%)',
      geminiUserSentLabel: 'Вход 64×64',
      geminiTimeoutError: 'Превышено время ожидания ответа Gemini (>34 сек). Попробуй ещё раз.',
      geminiModelHydrogen: 'Gemini 4 Hydrogen',
      geminiModelFlashLite: '3.1 Flash Lite',
      geminiSwitchToLiteBtn: 'Спросить 3.1 Flash Lite',
      geminiRetryBtn: 'Повторить',
      geminiDragHint: 'Потяни за шапку, чтобы переместить окно',
      geminiResetPos: 'По центру',
      diagDragCanvasHint: 'Потяни по холсту для поворота · отпусти — зафиксируется',
      diagDualAxisLabel: 'Обе (±)',
      diagDoneBtn: 'Готово',
      diagPostalLabel: 'Индекс',
      rightTabProbs: 'Вероятности 0–10',
      rightTabCollect: 'Быстрый сбор',
      saveAndNextTemplate: 'Сохранить + К фону',
      saveAndClearCanvas: 'Сохранить + Очистить',
      collectBlock1Short: 'Б1 · Станд.',
      collectBlock1Title: 'Блок 1 · Стандартный пунктир',
      collectBlock1Hint: 'Закрепи ровную рамку (100% ярк., линейка). Сперва «Не цифра», затем 0–9 по 3 раза.',
      collectBlock2Short: 'Б2 · Получ.',
      collectBlock2Title: 'Блок 2 · Полупрозрачный другой пунктир',
      collectBlock2Hint: 'Яркость 55%/25% и другой шаг пунктира — закрепи новый фон, «Не цифра», затем 0–9 × 3.',
      collectBlock3Short: 'Б3 · Рукой',
      collectBlock3Title: 'Блок 3 · Пунктир от руки',
      collectBlock3Hint: 'Нарисуй и закрепи пунктирную рамку от руки (без линейки). Сперва «Не цифра», затем 0–9 × 3.',
      collectBlock4Short: 'Б4 · Без фона',
      collectBlock4Title: 'Блок 4 · Без пунктира (индексные)',
      collectBlock4Hint: 'Открепи фон — пиши голые индексные цифры 0–9 по диагональной линейке по 3 варианта.',
      collectCurrentTarget: 'Сейчас пишем',
      collectVariantOf: 'вар.',
      collectNotDigitRow: 'Не цифра',
      collectDigitPrefix: 'Цифра',
      collectSaveOnly: 'Без сброса',
      collectResetPlan: 'Сброс таблицы',
      collectResetPlanConfirm: 'Сбросить галочки?',
      collectInspectDone: 'Открыть 64×64',
      collectUnpinForBlock4: 'Открепить и очистить',
      collectBlock4PinWarning: 'Фон ещё закреплён — открепи перед Блоком 4.',
      collectAllDoneBanner: 'Все 123 слота таблицы собраны!',
      sendToProjectBtn: 'Передать в проект',
      sendingToProjectBtn: 'Передаю…',
      sentToProjectPrefix: 'В проекте (data/repair_set_R.json)',
      sentToProjectErr: 'Не удалось сохранить выборку на сервер',
    },
    weights: {
      w2Title: 'Выходная голова W_head (11 классов × скрытый слой)',
      w2Subtitle: 'Строится напрямую из весов float32 выбранной модели.',
      filterAllClasses: 'Все классы',
      filterClassPrefix: 'Класс',
      oodClassShort: 'Вне (10)',
      sortByOrder: 'По порядку',
      sortByAbsWeight: 'По |W|',
      signLegendPos: 'Заливка: W > 0',
      signLegendNeg: 'Штриховка: W < 0',
      signLegendChanged: 'Красная рамка: изменённый синапс (dW ≠ 0)',
      colSynapse: 'Синапс',
      colClass: 'Класс',
      colNeuron: 'Нейрон',
      colW2: 'W_head',
      colW0: 'W0',
      colDW: 'dW',
      convTitle: 'Пространственные ядра Conv1',
      convSubtitle: 'Нажми на любой свёрточный фильтр, чтобы рассмотреть его ядро 3×3.',
      filterDialogTitle: 'Ядро фильтра Conv1',
      biasLabel: 'Смещение b1',
      normLabel: 'L2-норма',
      minMaxLabel: 'Мин / Макс',
      outgoingWeightsLabel: 'Матрица ядра 3×3',
      close: 'Закрыть',
    },
    model: {
      title: 'Карточка модели (CNN 64×64 · v4.0)',
      subtitle: 'Все 7 моделей активны и заверены SHA-256 (Этап A без SGD: 1. Базовая CNN, 2. Gemini 4 Hydrogen, 3. Интерактив Р1, 4. Интерактив Р2+, 5. CWSR; Этап B: 6. Рост +16, 7. Дообучение SGD).',
      roleHeading: 'Назначение выбранной модели',
      baseRoleTitle: 'Отправная точка · Базовая CNN (Модель 1)',
      baseRoleDesc: 'Стартовая базовая сеть, обученная на прямых, узких, сплюснутых, жирных/тонких цифрах 0–9 (наклон до ±58° и европейская «1») и классе 10 «Вне класса». Слоты 2–7 сравнивают автономную правку Gemini 4 Hydrogen, Интерактив Раунд 1 и Раунд 2+, CWSR, рост +N и полное дообучение SGD.',
      derivedRoleTitle: 'Усовершенствованная модель поверх Модели 1',
      derivedRoleDesc: 'Построена поверх Базовой CNN (Модель 1) с контролем изменённых весов и сохранением прежних доменов.',
      changedWeightsLabel: 'Изменено весов отн. Модели 1',
      hiddenLayerLabel: 'Ширина скрытого слоя h',
      scopeRuleLabel: 'Границы области',
      scopeRuleText: 'Одиночные цифры 0–9 (прямые, узкие, сплюснутые, наклон ±58°). Двузначные числа («10»), цветы и каракули относятся к классу 10 «Вне класса». Индексные пунктирные цифры из выборки R (R_train = 82, R_test = 48) проверяют Этап A и Этап B.',
      domainMetricsHeading: 'Измеренная точность по доменам',
      domainClean: 'Чистый MNIST',
      domainNarrow: 'Узкие',
      domainSquashed: 'Сплюснутые',
      domainRot45: 'Наклон (±58°)',
      domainThick: 'Жирный штрих',
      domainBlindOod: 'Отсев «Вне класса» (слеп.)',
      datasetHeading: 'Данные и препроцессинг',
      sourceLabel: 'Первоисточник',
      citationLabel: 'Ссылка для статьи',
      splitsLabel: 'Разбиение (train / val / test)',
      archHeading: 'Архитектура',
      archValueLabel: 'Топология',
      paramsLabel: 'Всего параметров',
      breakdownLabel: 'По слоям',
      recipeHeading: 'Рецепт обучения (Базовая CNN)',
      optimizerLabel: 'Оптимизатор и шаг',
      seedLabel: 'Фиксированный сид',
      epochsLabel: 'Эпохи (лучшая / всего)',
      augmentationLabel: 'Аугментация',
      metricsHeading: 'Точность на тесте MNIST (чистые)',
      testAccLabel: 'Точность на тесте MNIST',
      wilsonLabel: '95% дов. интервал Вильсона',
      valAccLabel: 'Точность на валидации',
      testLossLabel: 'Потери на тесте (cross-entropy)',
      costHeading: 'Вычислительные затраты',
      trainTimeLabel: 'Время работы',
      hardwareLabel: 'Среда и процессор',
      trainFlopsLabel: 'Оценка FLOPs (обучение)',
      inferFlopsLabel: 'FLOPs на 1 пример',
      peakMemLabel: 'Пиковая память RSS',
      confusionHeading: 'Матрица ошибок на тесте (n = 10 000, 11 классов)',
      confusionSubtitle: 'Строки — истинная цифра (0–9), столбцы — ответ сети (0–9 + класс 10 «Вне класса»).',
      trueAxis: 'Истина',
      predAxis: 'Ответ',
      hashesHeading: 'Хэши SHA-256 файлов данных и весов',
      fileCol: 'Файл',
      sizeCol: 'Размер',
      shaCol: 'SHA-256',
      scriptsHeading: 'Скрипты воспроизводимости',
      repairRHeading: 'Выборка ремонта R (контроль на индексных цифрах)',
      repairRTestLabel: 'Точность на отложенном R_test',
      repairRTrainLabel: 'Точность на обучении R_train',
    },
    experiment: {
      title: 'Бенчмарки (Пространство весов v4.0): Выборка R и базовые домены',
      subtitle: 'Полный двухэтапный бенчмарк из 7 моделей (Этап A без SGD: 1→5; Этап B: 6. Рост +16, 7. Полное SGD) в равных условиях на отложенном R_test (n = 48), MNIST (n = 10 000) и слепом OOD.',
      loadingResults: 'Загружаю результаты v4.0…',
      goalLabel: 'Протокол эксперимента (v4.1.0 · Этапы A (1–5) и B (6–7) завершены · 7/7 работают)',
      goalText:
        'Модель 1 (Базовая CNN, 77 611 весов) проверяется на adversarial-выборке R из 130 индексных примеров (R_train = 82, строго отложенный R_test = 48). В Этапе A (0 SGD, без утечки R_test) Интерактив+ Слот 4 достиг 68,8% R_test, а замкнутая CWSR Слот 5 — 50,0% и 85,7% слепого OOD за 0,05 с. Этап B промерил градиентные ориентиры: 6. Рост +16 (12 480 весов, 6,2 с) дал 75,0% R_test и 87,2% слепого OOD, а 7. Полное SGD (68 971 изменённых весов, 62,9 с) — потолок 83,3% R_test при просадке слепого OOD до 81,6%.',
      filterAll: 'Все разделы',
      filterRef: '1. Базовая CNN по доменам',
      filterOod: '2. Класс 10 «Вне класса»',
      kpiRefTitle: 'Модель 1 Базовая (чистые / узкие / ±45°)',
      kpiSquashShearTitle: 'Наивная → Модель 1 (сплюсн. / наклон)',
      kpiOodTitle: 'Класс 10 «Вне класса» (слепой тест)',
      kpiSeriesTitle: 'Статус слотов экспериментов',
      kpiSeriesSub: 'Этап A (1–5) + Этап B (6–7) завершены (7/7 работают)',
      visualTitle: 'Модель 1 (Базовая CNN) против Наивного контроля (v2) (%)',
      visualSubtitle: 'Измеренная точность на базовых геометриях цифр и слепой отсев класса «Вне класса».',
      refSectionTitle: '1 · Модель 1 (Базовая CNN) против Наивного контроля по доменам (n = 10 000)',
      refSectionSubtitle: 'Точный тест Макнемара подтверждает статистический прирост мульти-доменного обучения.',
      familyCol: 'Домен',
      naiveCol: 'Наивная (v2)',
      refAccCol: 'Модель 1 Базовая',
      wilsonCol: '95% ДИ Вильсона',
      flipsCol: 'Сдвиги (+ / -)',
      mcnemarCol: 'McNemar p',
      oodSectionTitle: '2 · Класс 10 «Вне класса»: каракули, слепые спирографы, шум и Fashion-MNIST',
      oodSectionSubtitle: 'Top-1 доля отклонений (Класс 10) показывает срабатывание фильтра при рисовании не-цифр на холсте.',
      detectorCol: 'Детектор OOD',
      batchTitle: 'Проверка своего JSON-набора рисунков (64×64 или 28×28)',
      batchSubtitle: 'Загрузи JSON-файл ({ samples: [{ input64x64 | input28x28, trueLabel }] }) для проверки активных моделей v4.0.',
      uploadJson: 'Загрузить JSON-файл',
      batchEmpty: 'Файл с рисунками ещё не загружен.',
      batchError: 'Неверный формат JSON. Ожидается { samples: [{ input64x64 (или input28x28), trueLabel }] }.',
      slotsTitle: 'Реестр моделей v4.0 (7 слотов)',
      slotCol: 'Модель',
      classCol: 'Метод',
      statusCol: 'Статус',
      changedWeightsCol: 'Изм. весов',
      testAccCol: 'Точность (тест MNIST)',
      availableText: 'Работает',
      pendingText: 'Запланировано',
      classFilterRef: '1 · Стартовая базовая CNN',
      classFilterExpert: '2 · Автономная правка Gemini 4 Hydrogen (0 SGD)',
      classFilterInteractive: '3–4 · Интерактивная правка весов Gemini 4 Hydrogen (0 SGD)',
      classFilterCwsr: '5 · Правка весов CWSR (замкнутая математика)',
      classFilterExpandOod: '6 · Структурный рост (+N) на замороженной базе',
      classFilterClassic: '7 · Полное дообучение (SGD / Adam)',
      filterRepairR: '0. Выборка R (7 моделей)',
      repairRTitle: '0 · Выборка R: честный тест на отложенных индексных цифрах',
      repairRSubtitle: 'Строгая хронология: Этап A (0 SGD: 1. Базовая CNN → 2. Gemini 4 Hydrogen → 3. Интерактив Р1 → 4. Интерактив Р2+ → 5. CWSR) запечатан до запуска Этапа B (6. Рост +16 → 7. Полное SGD). Без утечки R_test.',
      rTestCol: 'R_test',
      rTrainCol: 'R_train',
      rBlocksCol: 'Б1 / Б2 / Б3 / Б4',
      blindOodCol: 'Слепой OOD',
      timeCol: 'Время',
      llmNotePrefix: 'Лог прямой правки LLM',
      llmInteractiveNotePrefix: 'Лог интерактивного Слота 3',
      llmInteractivePlusNotePrefix: 'Лог интерактива Слот 4+',
      stageBPendingNote: 'Этап B — ожидает завершения Этапа A',
      stageAInteractivePendingNote: 'Этап A2 — интерактив Gemini 4 Hydrogen (0 SGD, до CWSR)',
      stageACwsrDeferredNote: 'Этап A3 — отложена после слота 4, чтобы не давать подсказок диалогу',
      gradientFreeBadge: '0 SGD · без градиентных подсказок',
      histTitle: 'Пространство весов v4.0 · Гистограмма прогресса экспериментов (1 → 7)',
      histSubtitle: 'Сравнение всех 7 активных слотов по R_test (n = 48), MNIST 10k и слепому OOD: Интерактив 4+ лидирует в Этапе A без SGD (68,8%), CWSR 5 держит 85,7% OOD за 0,05с, Рост +16 даёт 75,0% / 87,2% OOD, а Полное SGD задаёт потолок 83,3%.',
      histModeOverview: '3 ключевые метрики',
      histModeBreakdown: 'Разбор 48 примеров R_test',
      histModeBlocks: 'По блокам Б1–Б4',
      histRTestLabel: 'R_test (индекс)',
      histMnistLabel: 'MNIST 10k',
      histBlindOodLabel: 'Слепой OOD',
      histFixedLabel: 'Исправлено отн. базы',
      histKeptLabel: 'Сохранено верным',
      histBrokenLabel: 'Сломано отн. базы',
      histErrorLabel: 'Осталось ошибочным',
      histQueuedBadge: 'Этап B · завершён',
      histQueuedDesc: 'Активен',
      histInteractiveQueuedBadge: 'Этап A2 · завершён',
      histInteractiveQueuedDesc: 'Активен',
      histCwsrQueuedBadge: 'Этап A3 · завершён',
      histCwsrQueuedDesc: 'Активен',
      histLeaderBadge: 'Общий лидер',
      histOverallLeaderFull: 'Лидер общего блока',
      histWeightSpaceLeaderBadge: 'Лидер 0-SGD',
      histWeightSpaceLeaderFull: 'Лидер пространства весов (0 SGD)',
      histModifiedLabel: 'изм. весов',
      histDeltaVsBase: 'к базе',
      histTakeawaySolvedLabel: 'Безградиентный Слот 4+ (68,8%, 117 в.) приближается к Росту +16 (75,0%, 12,5k в.) и SGD (83,3%, 69k в.)',
      histTakeawaySolvedBody: 'Все слоты бьют Базу (10,4%): Слот 4+ при 0 SGD берёт 68,8% (+28/-0, p=7,45e-9), а CWSR — 50,0% (+19/-0) за 0,05с; Рост +16 (12 480 в.) даёт 75,0% (36/48), а полное дообучение SGD (68 971 в.) — 83,3% (40/48).',
      histTakeawayMnistLabel: 'Чистый MNIST 10k и геометрия ±45° лучше сохраняются без разморозки свёрток',
      histTakeawayMnistBody: 'Этап A (95,87%–97,39%) и Рост +16 на замороженной базе (96,93% MNIST, 91,98% ±45°) удерживают геометрию, тогда как полное SGD (97,01% MNIST) роняет наклон ±45° до 87,05% и перетряхивает +134/-104 примеров.',
      histTakeawayTradeoffLabel: 'CWSR (85,7%) и Рост +16 (87,2%) опережают полное SGD (81,6%) по слепому OOD',
      histTakeawayTradeoffBody: 'Нуль-пространство CWSR (ratio=0,7, r_prin=3/96) и Рост +16 удерживают слепой OOD вблизи Базы (88,8%), а полное SGD проседает до 81,6%; Слот 4+ разменял часть OOD (65,8%) на 68,8% R_test у линейной границы W_head.',
    },
    about: {
      title: 'О проекте и научная методология',
      subtitle: 'Полная научная спецификация стенда Unseen Engine × ATDIGIT (64×64, v4.0) для рецензирования и независимого воспроизведения.',
      overviewHeading: 'Синтез исследования (UNSEEN ENGINE × ATDIGIT Research Lab)',
      overviewText: 'Независимое исследование Эндрю Турцевича (Andrew Turtsevych / Andrii G. Turtsevych, ORCID 0009-0006-3537-2332), объединяющее deep-tech стартап UNSEEN ENGINE — участника программы NVIDIA Inception, создающего синтетические среды и Монте-Карло верификацию хвостовых рисков (SMaR, sCVaR) для беспилотных автомобилей уровня L4/L5 (unseenengine.tech, cwsr.unseenengine.tech) — и нашу исследовательскую лабораторию ATDIGIT (30 000 участников AI-сообщества, atdigit.tech), на базе которой развёрнут открытый 64×64 бенчмарк и выборка R. Исследование опирается на аналитическую теорию CWSR (Turtsevych, 2026) и модели обратных дефектов физики конденсированного состояния 1995–1997 гг. (Барабаш, Сидоренко, Турцевич) и проверяет, можно ли устранять сбои нейросети напрямую в пространстве весов при 0 эпох SGD с полной SHA-256 воспроизводимостью.',
      ecosystemUnseenTitle: 'UNSEEN ENGINE — стартап беспилотного вождения и Physical AI (NVIDIA Inception)',
      ecosystemUnseenDesc: 'Deep-tech стартап под руководством Эндрю Турцевича, разрабатывающий процедурные синтетические данные, Counterfactual Weight-Space Repair (CWSR) и метрики хвостовых рисков (SMaR, sCVaR) для беспилотников L4/L5 (unseenengine.tech · cwsr.unseenengine.tech).',
      ecosystemAtdigitTitle: 'ATDIGIT — исследовательская лаборатория и AI-сообщество (30k)',
      ecosystemAtdigitDesc: 'Наша независимая исследовательская лаборатория и открытый инженерный хаб (atdigit.tech · @ATDIGIT), где размещён стенд 64×64 CNN и собрана adversarial-выборка R (n = 130).',
      unseenWebsiteLabel: 'UNSEEN ENGINE — unseenengine.tech',
      cwsrWebsiteLabel: 'Стенд CWSR — cwsr.unseenengine.tech',
      paperBlueprintHeading: 'Научная спецификация для статьи, грантов и воспроизведения',
      paperBlueprintSubtitle: 'Систематический протокол: цель, экономия вычислений без SGD, стеклянный ящик человек+LLM, архитектура CNN, рецепт базы, 4 барьера чистоты и предел разделимости Conv.',
      paperCards: [
        {
          tag: '01 · ЦЕЛЬ И ЗНАЧИМОСТЬ ДЛЯ ГРАНТОВ',
          title: 'Цель исследования, нулевой SGD и проверяемая безопасность',
          bullets: [
            'Доказать на строго отложенной adversarial-выборке (Repair Set R_test, n = 48), что систематические провалы обученной сети можно устранять прямым программированием в пространстве весов (0 эпох обратного распространения / SGD), снижая затраты на ремонт на порядки при сохранении чистого MNIST 10k.',
            'Связать теорию CWSR (Turtsevych, 2026) — восходящую к проекциям обратных дефектов в физике твёрдого тела 1995–1997 гг. — с полностью воспроизводимым 64×64 бенчмарком зрения для научного рецензирования и грантовой оценки.',
          ],
        },
        {
          tag: '02 · ЛОГИКА «СТЕКЛЯННОГО ЯЩИКА» И ОТКРЫТИЯ',
          title: 'Совместный разбор человек + LLM и аналитические правила',
          bullets: [
            'Диагноз: Базовая CNN проваливает выборку R (10,4%) в первую очередь из-за ложного срабатывания Класса 10 «Вне класса» и ложных аттракторов Класса 8 в голове W_head при виде пунктирной рамки — даже когда Conv1–Conv3 уже выделили штрихи цифры.',
            'Синергия интерактивного разбора: прямой аудит синапсов вскрывает конкретные механизмы сбоя (например, отрицательные w0[65] = -0,37 и w0[60] = -0,33 подавляли жирный «0» в рамке) и фиксирует границу разрешимости Conv1–Conv3, где тонкие 3–4px штрихи внутри яркого 100% пунктира сливаются в OOD-кластер.',
          ],
        },
        {
          tag: '03 · ПОЧЕМУ ВЫБРАНА ИМЕННО ЭТА CNN',
          title: 'Архитектура 64×64 Depthwise-Separable CNN (77 611 весов)',
          bullets: [
            'Топология: вход 64×64×1 → Conv1 (1→16, 3×3 stride 2, Pool 2×2) → DW/PW Conv2 (16→32, Pool 2×2) → DW/PW Conv3 (32→48, Pool 4×4) → Flatten 768 → FC1 (768→96, ReLU) → Линейная голова W_head (96→11).',
            'Почему выбрана: вход 64×64 сохраняет разрывы пунктира, теряемые в 28×28 (при этом сжатие 280→44×44 превращает кисть 3–4px в субпиксельный след ~0,65–0,85px, объясняя чувствительность к сдвигу COM на ±1px); DW/PW-блоки считают Float32-инференс в браузере (~1,47M FLOPs); а 96 ReLU-нейронов делают W_head (1 056 синапсов) полностью прозрачной.',
          ],
        },
        {
          tag: '04 · КАК СОЗДАНА БАЗОВАЯ СЕТЬ',
          title: 'Обучение Модели 1 (Базовая CNN, seed = 42)',
          bullets: [
            'Обучена с фиксированного seed = 42 оптимизатором Adam (lr 0,002→0,0002, batch 64, weight decay 1e-4) на 55 000 мульти-доменных цифр MNIST + 12 000 OOD-каракулей и шума, генерируемых заново каждую эпоху.',
            'Покрывает прямые, узкие, сплюснутые, жирные/тонкие штрихи, сдвиг, нуль с точкой, европейскую «1», повороты до ±58° и явный Класс 10 OOD. Лучший чекпоинт набирает 96,71% на MNIST test и 88,8% на слепом OOD.',
          ],
        },
        {
          tag: '05 · ПРОВЕРКА И СТАТИСТИКА',
          title: 'Независимый экзамен без утечек (Zero-Leakage Grid)',
          bullets: [
            '130 adversarial-примеров собраны с живого холста (Б1 чёткий пунктир, Б2 бледный пунктир, Б3 рукописные рамки, Б4 голые угловатые индексные цифры) и детерминированно разделены по хронологии: варианты 1–2 → R_train (n = 82); варианты 3+ → строго отложенный R_test (n = 48).',
            'Каждая модель одинаково оценивается на R_test (разбивка Б1–Б4, 95% ДИ Вильсона, точный парный критерий Макнемара p и флипы +исправлено/-сломано к Базе), чистом MNIST (10k), 4 аффинных доменах (4×10k) и 2 слепых OOD-генераторах (1k спирографов + 1k шума).',
          ],
        },
        {
          tag: '06 · ЧИСТОТА И ВОСПРОИЗВОДИМОСТЬ',
          title: '4 барьера против утечек и детерминированное повторение',
          bullets: [
            'Строгая хронология: (1) R_test никогда не попадает в промпты, кросс-валидацию CWSR/+N/SGD или обучение; (2) Этап A использует 0 эпох SGD и 0 градиентных подсказок; (3) Слоты 3–4 были запечатаны ДО запуска CWSR (слот 5); (4) Этап B (Рост +16, SGD) выполнен строго ПОСЛЕ завершения Этапа A.',
            'Полная воспроизводимость: фиксированные сиды PRNG (сплит seed=42, аугментация 31000+ep·997, OOD 81000+ep·1301, слепой тест 99911), клиентский расчёт Float32, живая проверка SHA-256 для всех 7 JSON весов, счётчики FLOPs и пакетная проверка пользовательских JSON.',
          ],
        },
      ],
      methodologyHeading: 'Хронологическая последовательность 7 экспериментов',
      methodologySubtitle: 'Строгий двухэтапный замок: Этап A (Модели 1→2→3→4→5, ноль SGD) завершён и зафиксирован по SHA-256 строго ДО запуска Этапа B (Модели 6→7).',
      methodologySteps: [
        {
          step: '01 · Замороженная база (Слот 1 · Активен)',
          title: '1. Базовая CNN (77 611 параметров, seed = 42, 0 правок)',
          body: 'Сильная 11-классовая базовая сеть на прямых и искажённых цифрах (±58°) плюс OOD-каракулях Класса 10. Показывает 96,71% на MNIST test и 88,8% на слепом OOD, но падает до 10,4% (5/48) на отложенном R_test, потому что пунктирные рамки вызывают ложное отнесение к Классу 10.',
        },
        {
          step: '02 · Автономная правка без SGD (Слот 2 · Активен)',
          title: '2. Правка весов Gemini 4 Hydrogen (78 изменённых синапсов W_head, 0 SGD)',
          body: 'Выполнена автономно только по контрастам активаций прямого прохода на R_train против номинального реплея (без градиентов потерь, без доступа к R_test). Подняла отложенный R_test с 10,4% до 56,3% (27/48, +23/-1, p = 2,98e-6) и улучшила MNIST 10k до 97,39%, но снизила слепой OOD до 52,9%.',
        },
        {
          step: '03 · Интерактивный Раунд 1 (Слот 3 · Сохранён нетронутым)',
          title: '3. Интерактивная правка весов Gemini 4 Hydrogen (Раунд 1: +30 правок поверх Слота 2, 97 всего, 0 SGD)',
          body: 'Сохранён нетронутым для честного сравнения раундов. В Раунде 1 поднял R_test до 60,4% (29/48, +25/-1, p = 8,05e-7), сохранил 96,29% чистого MNIST, восстановил слепой OOD до 57,7% (+4,8 п.п.; Replay OOD 83,1%), починил жирный «0», OOD-букву «П» и тонкую «3», и зафиксировал границу разрешимости Conv1–Conv3.',
        },
        {
          step: '04 · Интерактивный Раунд 2+ (Слот 4 · Новый лидер активен)',
          title: '4. Интерактивная правка весов Gemini 4 Hydrogen+ (Раунд 2+: +24 правки поверх Слота 3, 117 всего, 0 SGD)',
          body: 'Собран строго ДО CWSR и SGD по разбору новых скриншотов: снят перекос Class 0 на j62/j65/j17, разблокирована голая угловатая «6» через j65/j84, усилены OOD-детекторы j15/j75/j87 при запрете ложного w7[61]+. Поднял R_train 48,8% → 76,8% (63/82) и отложенный R_test 60,4% → 68,8% (33/48, +28/-0, p = 7,45e-9; Б1 — 91%, Б3 — 67%, Б4 — 69%) при удержании 96,29% MNIST и росте слепого OOD до 65,8% (+8,1 п.п.).',
        },
        {
          step: '05 · Замкнутая математика нуль-пространства (Слот 5 · Активен)',
          title: '5. Правка весов CWSR (420 правок W_head, P_⊥ r_prin = 3/96, 0 SGD, 0,05с)',
          body: 'Запущен строго ПОСЛЕ фиксации Слота 4: 2-фолд кросс-валидация на R_train (n = 82) + val5k выбрала ratio = 0,7, gamma = 150, boost = 4,0 (0 утечки R_test). Достигает 50,0% на R_test (24/48, +19/-0, p = 3,81e-6; Б4 — 62%) при сохранении 95,87% MNIST и 85,7% слепого OOD (98,0% шум OOD) за 52 мс.',
        },
        {
          step: '06–07 · Ориентиры Этапа B (Слоты 6 и 7 · Активны)',
          title: '6. Структурный рост +16 на замороженной базе → 7. Полное дообучение (SGD / Adam)',
          body: 'Запущены строго ПОСЛЕ запечатывания Этапа A: 2-фолд кросс-валидация на R_train + val5k выбрала k=+16 (lr=0,005, 35 эпох, 6,2с), дав 75,0% R_test (36/48, p=7,92e-9), 96,93% MNIST и 87,2% слепого OOD при 12 480 изменённых весов; Слот 7 (lr=0,001, 10 эпох, 62,9с, 68 971 изм. весов) задал потолок 83,3% R_test (40/48, p=2,84e-9) и 97,01% MNIST, но просел до 81,6% слепого OOD и 87,05% наклона ±45°.',
        },
      ],
      rulesHeading: 'Правила распознавания и границы классов',
      ruleDigitsTitle: 'Одиночные цифры 0–9',
      ruleDigitsDesc: 'Сеть классифицирует ровно одну изолированную цифру в кадре: тонкую, жирную, узкую, сплюснутую, нуль с точкой и европейскую наклонную «1».',
      ruleTiltTitle: 'База и цели выборки R',
      ruleTiltDesc: 'Модель 1 (Базовая CNN) изначально охватывает повороты в пределах ±58° и обычный почерк, тогда как Модели 2–5 (Этап A) и Модели 6–7 (Этап B) нацелены на Repair Set R (отложенный R_test = 48).',
      ruleOutTitle: 'Класс 10 · Вне класса',
      ruleOutDesc: 'Двузначные числа (например, «10»), геометрические фигуры, цветы, буквы и случайные каракули не относятся к одиночным цифрам 0–9 и маршрутизируются в Класс 10 («Вне класса»).',
      siteMapHeading: 'Навигация по сайту (6 разделов)',
      tabInspectDesc: 'Интерактивный холст 64×64 (Очистить, Повтор, Назад, Инверсия, Резинка, Карандаш) с живым 11-классовым softmax, картами Conv1, сеткой ReLU, объяснением вкладов синапсов и локальным сохранением с экспортом JSON.',
      tabWeightsDesc: 'Прямой инспектор каждого float32 веса в голове W_head (11 × hidden) активной модели и всех 16 ядер Conv1 3×3.',
      tabModelDesc: 'Динамический паспорт выбранной модели: число параметров, ширина скрытого слоя, точности по доменам, матрица ошибок и проверка SHA-256.',
      tabExperimentDesc: 'Фирменные вертикальные гистограммы прогресса и бенчмарки на Repair Set R (R_test n = 48), Базовая CNN против Наивного контроля, метрики Класса 10 OOD, пакетный тест JSON и реестр 7 слотов.',
      tabPaperDesc: 'Живой черновик научной статьи (стилистика Zenodo / arXiv) с динамическими таблицами 7 моделей, экспортом LaTeX (.tex) / Markdown, разбором синапсов и реестром SHA-256.',
      tabAboutDesc: 'Эта страница: архитектура исследования UNSEEN ENGINE × ATDIGIT, научная спецификация для статьи и грантов, хронология 7 экспериментов, карта сайта и ссылки.',
      modelsHeading: 'Линейка моделей в верхней панели (1–7)',
      modelsSubtitle: 'Этап A (Слоты 1–5) и Этап B (6. Рост +16, 7. Дообучение SGD) завершены и заверены SHA-256 (7/7 слотов).',
      linksHeading: 'Экосистема и ссылки автора',
      websiteLabel: 'Лаборатория ATDIGIT — atdigit.tech',
      youtubeLabel: 'YouTube-канал ATDIGIT',
    },
  },
  uk: {
    brandTitle: 'UNSEEN ENGINE · ПРОСТІР ВАГ',
    appVersion: 'v4.1.0',
    nav: {
      inspect: 'Перевірка',
      weights: 'Ваги',
      model: 'Картка моделі',
      experiment: 'Бенчмарки',
      paper: 'Стаття',
      about: 'Про проєкт',
    },
    theme: {
      light: 'Світла',
      dark: 'Темна',
      toggleLabel: 'Тема',
    },
    langButtonLabel: 'UA',
    stateLabel: 'Модель',
    nextStageStub: 'Очікує черги хронологічно (ізоляція від підказок)',
    loadingManifest: 'Завантажую manifest.json та ваги CNN…',
    loadError: 'Не вдалося завантажити manifest.json або файл ваг CNN.',
    htmlFallbackError: 'Замість JSON ваг сервер повернув HTML (онови сторінку або перезапусти сервер).',
    retryLoad: 'Повторити',
    inspect: {
      canvasTitle: 'Полотно малювання',
      canvasHint: 'Намалюй одну цифру 0–9 (пряму, вузьку, сплюснуту, під кутом або пунктирну/індексну) чи фігуру для тесту класу 10.',
      scopeRule: 'Правило: поодинокі цифри 0–9 (нахил до ±58° у Моделі 1 Базова CNN). Двозначні числа та малюнки → «Поза класом».',
      clear: 'Очистити',
      undo: 'Назад',
      redo: 'Повтор',
      draw: 'Олівець',
      eraser: 'Гумка',
      invert: 'Інверсія',
      strokeWidth: 'Товщина штриха',
      pxUnit: 'пікс.',
      networkInputTitle: 'Вхід мережі 64×64',
      networkInputEmpty: 'Порожній вхід',
      minStrokeWarning: 'Штрих замалий (фільтр шуму)',
      polarityInvertedNote: 'Тло інвертовано',
      bboxLabel: 'Рамка',
      comLabel: 'Центр мас',
      activePxLabel: 'Активних пікс.',
      resultTitle: 'Відповідь CNN (11 класів)',
      singleAttemptNote: 'Цифри 0–9 + клас 10 «Поза класом» (усе, що не є поодинокою цифрою).',
      top1Label: 'Top-1 відповідь',
      oodLabel: 'Поза класом',
      confidenceLabel: 'Ймовірність',
      logitLabel: 'Логіт',
      probsTitle: 'Ймовірності класів 0–9 + Поза класом',
      probsHint: 'Натисни на будь-який клас, щоб побачити внески синапсів голови нижче.',
      drawPrompt: 'Намалюй цифру або фігуру на полотні, щоб запустити CNN.',
      whatNetworkSees: 'Що бачить згорткова мережа',
      conv1MapsTitle: 'Карти ознак Conv1',
      hiddenGridTitle: 'Передвихідний шар ReLU h',
      hiddenGridLegendPos: 'Заливка: активація > 0',
      hiddenGridLegendZero: 'Контур: нуль (неактивний)',
      topContribTitle: '10 найбільших внесків голови у клас',
      selectedClassPrefix: 'Клас',
      colNeuron: 'Нейрон',
      colActivation: 'h_j',
      colWeightW2: 'W_head',
      colContribution: 'h_j · W',
      saveSectionTitle: 'Зберегти приклад для перевірки / донавчання (64×64)',
      trueLabelPrompt: 'Вкажи істинну мітку:',
      saveExample: 'Зберегти приклад',
      savedCountLabel: 'Збережено прикладів',
      copyJson: 'Скопіювати JSON',
      copied: 'Скопійовано',
      clearSaved: 'Очистити список',
      savedEmpty: 'Збережених прикладів ще немає. Намалюй фігуру, вибери мітку (0–9 або Поза класом) і збережи.',
      predictedPrefix: 'Мережа',
      truePrefix: 'Мітка',
      mismatchLabel: 'Помилка',
      removeSample: 'Видалити',
      downloadJson: 'Завантажити JSON',
      importJson: 'Імпорт JSON',
      savedFeedback: 'Збережено',
      confirmClearPrompt: 'Видалити всі?',
      confirmRemovePrompt: 'Видалити?',
      confirmYes: 'Так',
      confirmCancel: 'Скасувати',
      importError: 'Не вдалося прочитати JSON-файл',
      cursorBrush: 'Пензель ○',
      cursorCross: 'Хрестик +',
      cursorToggleTitle: 'Перемкнути кружечок діаметра та хрестик (CapsLock)',
      mismatchesCountLabel: 'Помилок',
      browserProtectedNote: 'БД браузера: localStorage + IndexedDB',
      importSummaryPrefix: 'JSON перевірено',
      importAddedLabel: 'додано',
      importAlreadyPresentLabel: 'усі вже в списку',
      rulerFree: 'Вільно',
      rulerOrtho: 'Лінійка ┼',
      rulerDiag: 'Діаг. ╱',
      diagAngleTitle: 'Кут діагональної лінійки',
      diagPreset45: '±45°',
      diagPreset60: '±60°',
      diagPreset72: '±72° (індекс)',
      diagPreset30: '±30°',
      diagPresetAll8: '45° / 90°',
      lineStyleSolid: 'Суцільний',
      lineStyleDashed: 'Пунктир',
      inkBrightnessLabel: 'Яскравість',
      pinTemplate: 'Закріпити тло',
      resetToTemplate: 'До тла',
      clearTemplate: 'Зняти тло',
      templatePinnedHint: 'Тло закріплено',
      previewModalTitle: 'Перегляд прикладу (вхід CNN 64×64)',
      savedModelPredLabel: 'При збереженні',
      currentModelPredLabel: 'Поточна модель',
      clickToEnlargeHint: 'Натисни на приклад, щоб збільшити',
      prevSample: 'Назад',
      nextSample: 'Вперед',
      dashDensityLabel: 'Крок пунктира',
      responseModeCnn: 'Активна CNN',
      responseModeLlm: 'Gemini 4 Hydrogen',
      responseModeBadgeOoc: 'Поза конкурсом · думка',
      askGeminiBtn: 'Запитати Gemini 4 Hydrogen',
      askingGeminiBtn: 'Запитую Gemini 4 Hydrogen…',
      geminiPromptHint: 'Надіслати точний вхід 64×64 у Gemini 4 Hydrogen: поверне ймовірності у % по 11 класах і пояснення.',
      geminiReasoningLabel: 'Думка Gemini 4 Hydrogen',
      geminiCostMeta: 'Затримка і токени',
      geminiCompareCnn: 'Активна CNN',
      geminiOutdatedNote: 'Малюнок змінився — натисни ще раз, щоб оновити думку Gemini.',
      geminiCornerBtn: 'Запитати Gemini · поза конкурсом',
      geminiChatTitle: 'Чат із Gemini (поза конкурсом)',
      geminiEmptyChat: 'Намалюй цифру на полотні й натисни кнопку нижче — обрана модель Gemini дасть другу думку в % по 11 класах і пояснення поза основним експериментом.',
      geminiSendCurrent: 'Надіслати поточний 64×64',
      geminiClearChat: 'Очистити',
      geminiHtmlError: 'Сервер повернув HTML замість JSON (онови сторінку dev-сервера або перезапусти повний сервер).',
      geminiProbsToggle: 'Ймовірності по 11 класах (%)',
      geminiUserSentLabel: 'Вхід 64×64',
      geminiTimeoutError: 'Перевищено час очікування відповіді Gemini (>34 сек). Спробуй ще раз.',
      geminiModelHydrogen: 'Gemini 4 Hydrogen',
      geminiModelFlashLite: '3.1 Flash Lite',
      geminiSwitchToLiteBtn: 'Запитати 3.1 Flash Lite',
      geminiRetryBtn: 'Повторити',
      geminiDragHint: 'Потягни за шапку, щоб перемістити вікно',
      geminiResetPos: 'По центру',
      diagDragCanvasHint: 'Потягни по полотну для повороту · відпусти — зафіксується',
      diagDualAxisLabel: 'Обидві (±)',
      diagDoneBtn: 'Готово',
      diagPostalLabel: 'Індекс',
      rightTabProbs: 'Ймовірності 0–10',
      rightTabCollect: 'Швидкий збір',
      saveAndNextTemplate: 'Зберегти + До тла',
      saveAndClearCanvas: 'Зберегти + Очистити',
      collectBlock1Short: 'Б1 · Станд.',
      collectBlock1Title: 'Блок 1 · Стандартний пунктир',
      collectBlock1Hint: 'Закріпи рівну рамку (100% яскр., лінійка). Спочатку «Не цифра», потім 0–9 по 3 рази.',
      collectBlock2Short: 'Б2 · Напівпр.',
      collectBlock2Title: 'Блок 2 · Напівпрозорий інший пунктир',
      collectBlock2Hint: 'Яскравість 55%/25% та інший крок пунктира — закріпи нове тло, «Не цифра», потім 0–9 × 3.',
      collectBlock3Short: 'Б3 · Рукою',
      collectBlock3Title: 'Блок 3 · Пунктир від руки',
      collectBlock3Hint: 'Намалюй і закріпи пунктирну рамку від руки. Спочатку «Не цифра», потім 0–9 × 3.',
      collectBlock4Short: 'Б4 · Без тла',
      collectBlock4Title: 'Блок 4 · Без пунктира (індексні)',
      collectBlock4Hint: 'Відкріпи тло — пиши голі індексні цифри 0–9 по діагональній лінійці по 3 варіанти.',
      collectCurrentTarget: 'Зараз пишемо',
      collectVariantOf: 'вар.',
      collectNotDigitRow: 'Не цифра',
      collectDigitPrefix: 'Цифра',
      collectSaveOnly: 'Без скидання',
      collectResetPlan: 'Скинути таблицю',
      collectResetPlanConfirm: 'Скинути позначки?',
      collectInspectDone: 'Відкрити 64×64',
      collectUnpinForBlock4: 'Відкріпити й очистити',
      collectBlock4PinWarning: 'Тло ще закріплене — відкріпи перед Блоком 4.',
      collectAllDoneBanner: 'Усі 123 слоти таблиці зібрано!',
      sendToProjectBtn: 'Передати в проєкт',
      sendingToProjectBtn: 'Передаю…',
      sentToProjectPrefix: 'У проєкті (data/repair_set_R.json)',
      sentToProjectErr: 'Не вдалося зберегти вибірку на сервер',
    },
    weights: {
      w2Title: 'Вихідна голова W_head (11 класів × прихований шар)',
      w2Subtitle: 'Будується безпосередньо із ваг float32 вибраної моделі.',
      filterAllClasses: 'Усі класи',
      filterClassPrefix: 'Клас',
      oodClassShort: 'Поза (10)',
      sortByOrder: 'За порядком',
      sortByAbsWeight: 'За |W|',
      signLegendPos: 'Заливка: W > 0',
      signLegendNeg: 'Штрихування: W < 0',
      signLegendChanged: 'Червона рамка: змінений синапс (dW ≠ 0)',
      colSynapse: 'Синапс',
      colClass: 'Клас',
      colNeuron: 'Нейрон',
      colW2: 'W_head',
      colW0: 'W0',
      colDW: 'dW',
      convTitle: 'Просторові ядра Conv1',
      convSubtitle: 'Натисни на будь-який згортковий фільтр, щоб переглянути його ядро 3×3.',
      filterDialogTitle: 'Ядро фільтра Conv1',
      biasLabel: 'Зсув b1',
      normLabel: 'L2-норма',
      minMaxLabel: 'Мін / Макс',
      outgoingWeightsLabel: 'Матриця ядра 3×3',
      close: 'Закрити',
    },
    model: {
      title: 'Картка моделі (CNN 64×64 · v4.0)',
      subtitle: 'Усі 7 моделей активні та завірені SHA-256 (Етап A без SGD: 1. Базова CNN, 2. Gemini 4 Hydrogen, 3. Інтерактив Р1, 4. Інтерактив Р2+, 5. CWSR; Етап B: 6. Ріст +16, 7. Донавчання SGD).',
      roleHeading: 'Призначення вибраної моделі',
      baseRoleTitle: 'Відправна точка · Базова CNN (Модель 1)',
      baseRoleDesc: 'Стартова базова мережа, навчена на прямих, вузьких, сплюснутих, жирних/тонких цифрах 0–9 (нахил до ±58° і європейська «1») та класі 10 «Поза класом». Слоти 2–7 порівнюють автономну Gemini 4 Hydrogen, Інтерактив Раунд 1 і Раунд 2+, CWSR, ріст +N та повне донавчання SGD.',
      derivedRoleTitle: 'Оновлена модель поверх Моделі 1',
      derivedRoleDesc: 'Побудована поверх Базової CNN (Модель 1) із контролем змінених ваг та збереженням попередніх доменів.',
      changedWeightsLabel: 'Змінено ваг відн. Моделі 1',
      hiddenLayerLabel: 'Ширина прихованого шару h',
      scopeRuleLabel: 'Межі області',
      scopeRuleText: 'Поодинокі цифри 0–9 (прямі, вузькі, сплюснуті, нахил ±58°). Двозначні числа («10»), квіти та каракулі потрапляють у клас 10 «Поза класом». Індексні пунктирні цифри з вибірки R (R_train = 82, R_test = 48) перевіряють Етап A та Етап B.',
      domainMetricsHeading: 'Виміряна точність по доменах',
      domainClean: 'Чистий MNIST',
      domainNarrow: 'Вузькі',
      domainSquashed: 'Сплюснуті',
      domainRot45: 'Нахил (±58°)',
      domainThick: 'Жирний штрих',
      domainBlindOod: 'Відсів «Поза класом»',
      datasetHeading: 'Дані та препроцесинг',
      sourceLabel: 'Першоджерело',
      citationLabel: 'Посилання для статті',
      splitsLabel: 'Розбиття (train / val / test)',
      archHeading: 'Архітектура',
      archValueLabel: 'Топологія',
      paramsLabel: 'Усього параметрів',
      breakdownLabel: 'За шарами',
      recipeHeading: 'Рецепт навчання (Базова CNN)',
      optimizerLabel: 'Оптимізатор і крок',
      seedLabel: 'Фіксований сід',
      epochsLabel: 'Епохи (найкраща / усього)',
      augmentationLabel: 'Аугментація',
      metricsHeading: 'Точність на тесті MNIST (чисті)',
      testAccLabel: 'Точність на тесті MNIST',
      wilsonLabel: '95% дов. інтервал Вільсона',
      valAccLabel: 'Точність на валидації',
      testLossLabel: 'Втрати на тесті (cross-entropy)',
      costHeading: 'Обчислювальні витрати',
      trainTimeLabel: 'Час роботи',
      hardwareLabel: 'Середовище та процесор',
      trainFlopsLabel: 'Оцінка FLOPs (навчання)',
      inferFlopsLabel: 'FLOPs на 1 приклад',
      peakMemLabel: 'Пікова пам’ять RSS',
      confusionHeading: 'Матриця помилок на тесті (n = 10 000, 11 класів)',
      confusionSubtitle: 'Рядки — істинна цифра (0–9), стовпці — відповідь мережі (0–9 + клас 10 «Поза класом»).',
      trueAxis: 'Істина',
      predAxis: 'Відповідь',
      hashesHeading: 'Хеші SHA-256 файлів даних і ваг',
      fileCol: 'Файл',
      sizeCol: 'Розмір',
      shaCol: 'SHA-256',
      scriptsHeading: 'Скрипти відтворюваності',
      repairRHeading: 'Вибірка ремонту R (контроль на індексних цифрах)',
      repairRTestLabel: 'Точність на відкладеному R_test',
      repairRTrainLabel: 'Точність на навчанні R_train',
    },
    experiment: {
      title: 'Бенчмарки (Простір ваг v4.0): Вибірка R і базові домени',
      subtitle: 'Повний двоетапний бенчмарк із 7 моделей (Етап A без SGD: 1→5; Етап B: 6. Ріст +16, 7. Повне SGD) на відкладеному R_test (n = 48), MNIST (n = 10 000) та сліпому OOD.',
      loadingResults: 'Завантажую результати v4.0…',
      goalLabel: 'Протокол експерименту (v4.1.0 · Етапи A (1–5) та B (6–7) завершено · 7/7 працюють)',
      goalText:
        'Модель 1 (Базова CNN, 77 611 ваг) перевіряється на adversarial-вибірці R зі 130 індексних прикладів (R_train = 82, суворо відкладений R_test = 48). В Етапі A (0 SGD, без витоку R_test) Інтерактив+ Слот 4 взяв 68,8% R_test, а замкнута CWSR Слот 5 — 50,0% та 85,7% сліпого OOD за 0,05 с. Етап B виміряв градієнтні стелі: 6. Ріст +16 (12 480 ваг, 6,2 с) дав 75,0% R_test і 87,2% сліпого OOD, а 7. Повне SGD (68 971 змінених ваг, 62,9 с) — 83,3% R_test за просідання сліпого OOD до 81,6%.',
      filterAll: 'Усі розділи',
      filterRef: '1. Базова CNN по доменах',
      filterOod: '2. Клас 10 «Поза класом»',
      kpiRefTitle: 'Модель 1 Базова (чисті / вузькі / ±45°)',
      kpiSquashShearTitle: 'Наївна → Модель 1 (сплюсн. / нахил)',
      kpiOodTitle: 'Клас 10 «Поза класом» (сліпий тест)',
      kpiSeriesTitle: 'Статус слотів експериментів',
      kpiSeriesSub: 'Етап A (1–5) + Етап B (6–7) завершено (7/7 працюють)',
      visualTitle: 'Модель 1 (Базова CNN) проти Наївного контролю (v2) (%)',
      visualSubtitle: 'Виміряна точність на базових геометріях цифр і сліпий відсів класу «Поза класом».',
      refSectionTitle: '1 · Модель 1 (Базова CNN) проти Наївного контролю по доменах (n = 10 000)',
      refSectionSubtitle: 'Точний тест Макнемара підтверджує статистичний приріст мульти-доменного навчання.',
      familyCol: 'Домен',
      naiveCol: 'Наївна (v2)',
      refAccCol: 'Модель 1 Базова',
      wilsonCol: '95% ДІ Вільсона',
      flipsCol: 'Зсуви (+ / -)',
      mcnemarCol: 'McNemar p',
      oodSectionTitle: '2 · Клас 10 «Поза класом»: каракулі, сліпі спірографи, шум та Fashion-MNIST',
      oodSectionSubtitle: 'Top-1 частка відхилень (Клас 10) показує безпосереднє спрацювання фільтра при малюванні не-цифр.',
      detectorCol: 'Детектор OOD',
      batchTitle: 'Перевірка власного JSON-набору рисунків (64×64 або 28×28)',
      batchSubtitle: 'Завантаж JSON-файл ({ samples: [{ input64x64 | input28x28, trueLabel }] }) для перевірки активних моделей v4.0.',
      uploadJson: 'Завантажити JSON-файл',
      batchEmpty: 'Файл із рисунками ще не завантажено.',
      batchError: 'Невірний формат JSON. Очікується { samples: [{ input64x64 (або input28x28), trueLabel }] }.',
      slotsTitle: 'Реєстр моделей v4.0 (7 слотів)',
      slotCol: 'Модель',
      classCol: 'Метод',
      statusCol: 'Статус',
      changedWeightsCol: 'Змін. ваг',
      testAccCol: 'Точність (тест MNIST)',
      availableText: 'Працює',
      pendingText: 'Заплановано',
      classFilterRef: '1 · Стартова базова CNN',
      classFilterExpert: '2 · Автономна правка Gemini 4 Hydrogen (0 SGD)',
      classFilterInteractive: '3–4 · Інтерактивна правка ваг Gemini 4 Hydrogen (0 SGD)',
      classFilterCwsr: '5 · Правка ваг CWSR (замкнута математика)',
      classFilterExpandOod: '6 · Структурний ріст (+N) на замороженій базі',
      classFilterClassic: '7 · Повне донавчання (SGD / Adam)',
      filterRepairR: '0. Вибірка R (7 моделей)',
      repairRTitle: '0 · Вибірка R: чесний тест на відкладених індексних цифрах',
      repairRSubtitle: 'Сувора хронологія: Етап A (0 SGD: 1. Базова CNN → 2. Gemini 4 Hydrogen → 3. Інтерактив Р1 → 4. Інтерактив Р2+ → 5. CWSR) зафіксовано до Етапу B (6. Ріст +16 → 7. Повне SGD). Без витоку R_test.',
      rTestCol: 'R_test',
      rTrainCol: 'R_train',
      rBlocksCol: 'Б1 / Б2 / Б3 / Б4',
      blindOodCol: 'Сліпий OOD',
      timeCol: 'Час',
      llmNotePrefix: 'Лог прямої правки LLM',
      llmInteractiveNotePrefix: 'Лог інтерактивного Слота 3',
      llmInteractivePlusNotePrefix: 'Лог інтерактива Слот 4+',
      stageBPendingNote: 'Етап B — очікує завершення Етапу A',
      stageAInteractivePendingNote: 'Етап A2 — інтерактивна правка Gemini 4 Hydrogen (0 SGD, до CWSR)',
      stageACwsrDeferredNote: 'Етап A3 — перенесена після слота 4, щоб не давати підказок діалогу',
      gradientFreeBadge: '0 SGD · без градієнтних підказок',
      histTitle: 'Простір ваг v4.0 · Гістограма прогресу експериментів (1 → 7)',
      histSubtitle: 'Порівняння всіх 7 активних слотів за R_test (n = 48), MNIST 10k і сліпим OOD: Інтерактив 4+ лідирує в Етапі A без SGD (68,8%), CWSR 5 тримає 85,7% OOD за 0,05с, Ріст +16 дає 75,0% / 87,2% OOD, а Повне SGD задає стелю 83,3%.',
      histModeOverview: '3 ключові метрики',
      histModeBreakdown: 'Розбір 48 прикладів R_test',
      histModeBlocks: 'По блоках Б1–Б4',
      histRTestLabel: 'R_test (індекс)',
      histMnistLabel: 'MNIST 10k',
      histBlindOodLabel: 'Сліпий OOD',
      histFixedLabel: 'Виправлено відн. бази',
      histKeptLabel: 'Збережено вірним',
      histBrokenLabel: 'Зламано відн. бази',
      histErrorLabel: 'Залишилось помилковим',
      histQueuedBadge: 'Етап B · завершено',
      histQueuedDesc: 'Активний',
      histInteractiveQueuedBadge: 'Етап A2 · завершено',
      histInteractiveQueuedDesc: 'Активний',
      histCwsrQueuedBadge: 'Етап A3 · завершено',
      histCwsrQueuedDesc: 'Активний',
      histLeaderBadge: 'Заг. лідер',
      histOverallLeaderFull: 'Лідер загального блоку',
      histWeightSpaceLeaderBadge: 'Лідер 0-SGD',
      histWeightSpaceLeaderFull: 'Лідер простору ваг (0 SGD)',
      histModifiedLabel: 'змін. ваг',
      histDeltaVsBase: 'до бази',
      histTakeawaySolvedLabel: 'Безградієнтний Слот 4+ (68,8%, 117 в.) наближається до Росту +16 (75,0%, 12,5k в.) і SGD (83,3%, 69k в.)',
      histTakeawaySolvedBody: 'Усі слоти переважають Базу (10,4%): Слот 4+ при 0 SGD бере 68,8% (+28/-0, p=7,45e-9), CWSR — 50,0% (+19/-0) за 0,05с; Ріст +16 (12 480 в.) дає 75,0% (36/48), а повне донавчання SGD (68 971 в.) — 83,3% (40/48).',
      histTakeawayMnistLabel: 'Чистий MNIST 10k і геометрія ±45° краще тримаються без розморозки згорток',
      histTakeawayMnistBody: 'Етап A (95,87%–97,39%) і Ріст +16 на замороженій базі (96,93% MNIST, 91,98% ±45°) зберігають геометрію, тоді як повне SGD (97,01% MNIST) знижує нахил ±45° до 87,05% і перетрясає +134/-104 прикладів.',
      histTakeawayTradeoffLabel: 'CWSR (85,7%) і Ріст +16 (87,2%) випереджають повне SGD (81,6%) за сліпим OOD',
      histTakeawayTradeoffBody: 'Нуль-простір CWSR (ratio=0,7, r_prin=3/96) і Ріст +16 тримають сліпий OOD поблизу Бази (88,8%), тоді як повне SGD падає до 81,6%; Слот 4+ розміняв частину OOD (65,8%) на 68,8% R_test біля лінійної межі W_head.',
    },
    about: {
      title: 'Про проєкт і наукова методологія',
      subtitle: 'Повна наукова специфікація стенда Unseen Engine × ATDIGIT (64×64, v4.0) для рецензування та незалежного відтворення.',
      overviewHeading: 'Синтез дослідження (UNSEEN ENGINE × ATDIGIT Research Lab)',
      overviewText: 'Незалежне дослідження Ендрю Турцевича (Andrew Turtsevych / Andrii G. Turtsevych, ORCID 0009-0006-3537-2332), що поєднує deep-tech стартап UNSEEN ENGINE — учасника програми NVIDIA Inception, який створює синтетичні середовища й Монте-Карло верифікацію хвостових ризиків (SMaR, sCVaR) для безпілотних авто рівня L4/L5 (unseenengine.tech, cwsr.unseenengine.tech) — та нашу дослідницьку лабораторію ATDIGIT (30 000 учасників AI-спільноти, atdigit.tech), на базі якої розгорнуто відкритий 64×64 бенчмарк і вибірку R. Робота спирається на аналітичну теорію CWSR (Turtsevych, 2026) та моделі зворотних дефектів фізики конденсованого стану 1995–1997 рр. (Барабаш, Сидоренко, Турцевич) і перевіряє, чи можна усувати збої нейромережі напряму в просторі ваг за 0 епох SGD із повною SHA-256 відтворюваністю.',
      ecosystemUnseenTitle: 'UNSEEN ENGINE — стартап безпілотного водіння та Physical AI (NVIDIA Inception)',
      ecosystemUnseenDesc: 'Deep-tech стартап під керівництвом Ендрю Турцевича, що розробляє процедурні синтетичні дані, Counterfactual Weight-Space Repair (CWSR) та метрики хвостових ризиків (SMaR, sCVaR) для безпілотників L4/L5 (unseenengine.tech · cwsr.unseenengine.tech).',
      ecosystemAtdigitTitle: 'ATDIGIT — дослідницька лабораторія та AI-спільнота (30k)',
      ecosystemAtdigitDesc: 'Наша незалежна дослідницька лабораторія і відкритий інженерний хаб (atdigit.tech · @ATDIGIT), де розміщено стенд 64×64 CNN і зібрано adversarial-вибірку R (n = 130).',
      unseenWebsiteLabel: 'UNSEEN ENGINE — unseenengine.tech',
      cwsrWebsiteLabel: 'Стенд CWSR — cwsr.unseenengine.tech',
      paperBlueprintHeading: 'Наукова специфікація для статті, грантів і відтворення',
      paperBlueprintSubtitle: 'Систематичний протокол: мета, економія обчислень без SGD, прозорий розбір людина+LLM, архітектура CNN, рецепт бази, 4 бар’єри чистоти й межі роздільності Conv.',
      paperCards: [
        {
          tag: '01 · МЕТА Й ЗНАЧУЩІСТЬ ДЛЯ ГРАНТІВ',
          title: 'Мета дослідження, нульовий SGD і верифікована безпека',
          bullets: [
            'Довести на суворо відкладеній adversarial-вибірці (Repair Set R_test, n = 48), що систематичні провали навченої мережі можна усувати прямим програмуванням у просторі ваг (0 епох зворотного поширення / SGD), знижуючи обчислювальні витрати на порядки зі збереженням чистого MNIST 10k.',
            'Поєднати теорію CWSR (Turtsevych, 2026) — що сходить до проєкцій зворотних дефектів у фізиці твердого тіла 1995–1997 рр. — із повністю відтворюваним 64×64 бенчмарком зору для наукового рецензування та грантової експертизи.',
          ],
        },
        {
          tag: '02 · ЛОГІКА «ПРОЗОРОЇ КОРОБКИ» Й ВІДКРИТТЯ',
          title: 'Спільний розбір людина + LLM і аналітичні правила',
          bullets: [
            'Діагноз: Базова CNN провалює вибірку R (10,4%) насамперед через хибне спрацьовування Класу 10 «Поза класом» і хибні аттрактори Класу 8 у голові W_head при появі пунктирної рамки — навіть коли Conv1–Conv3 вже виділили штрихи цифри.',
            'Синергія інтерактивного розбору: прямий аудит синапсів виявляє конкретні механізми збою (наприклад, від’ємні w0[65] = -0,37 і w0[60] = -0,33 придушували жирний «0» у рамці) та фіксує межу роздільності Conv1–Conv3, де тонкі 3–4px штрихи всередині яскравого 100% пунктира зливаються в OOD-кластер.',
          ],
        },
        {
          tag: '03 · ЧОМУ ОБРАЛИ САМЕ ЦЮ CNN',
          title: 'Архітектура 64×64 Depthwise-Separable CNN (77 611 ваг)',
          bullets: [
            'Топологія: вхід 64×64×1 → Conv1 (1→16, 3×3 stride 2, Pool 2×2) → DW/PW Conv2 (16→32, Pool 2×2) → DW/PW Conv3 (32→48, Pool 4×4) → Flatten 768 → FC1 (768→96, ReLU) → Лінійна голова W_head (96→11).',
            'Чому обрана: вхід 64×64 зберігає прогалини пунктира, які втрачаються в 28×28 (водночас стиснення 280→44×44 перетворює пензель 3–4px на субпіксельний слід ~0,65–0,85px, пояснюючи чутливість до зсуву COM на ±1px); DW/PW-блоки рахують Float32-інференс у браузері (~1,47M FLOPs); а 96 ReLU-нейронів роблять W_head (1 056 синапсів) цілком прозорою.',
          ],
        },
        {
          tag: '04 · ЯК СТВОРЕНА БАЗОВА МЕРЕЖА',
          title: 'Навчання Моделі 1 (Базова CNN, seed = 42)',
          bullets: [
            'Навчена з фіксованого seed = 42 оптимізатором Adam (lr 0,002→0,0002, batch 64, weight decay 1e-4) на 55 000 мульти-доменних цифр MNIST + 12 000 OOD-каракуль та шуму, що генеруються наново щоепохи.',
            'Охоплює прямі, вузькі, сплюснуті, жирні/тонкі штрихи, зсув, нуль із крапкою, європейську «1», нахил до ±58° та явний Клас 10 OOD. Найкращий чекпоінт дає 96,71% на MNIST test і 88,8% на сліпому OOD.',
          ],
        },
        {
          tag: '05 · ПЕРЕВІРКА Й СТАТИСТИКА',
          title: 'Незалежний іспит без витоків (Zero-Leakage Grid)',
          bullets: [
            '130 adversarial-прикладів зібрано з живого полотна (Б1 чіткий пунктир, Б2 блідий пунктир, Б3 рукописні рамки, Б4 голі кутасті індексні цифри) і детерміновано поділено за хронологією: варіанти 1–2 → R_train (n = 82); варіанти 3+ → суворо відкладений R_test (n = 48).',
            'Кожна модель однаково оцінюється на R_test (розбивка Б1–Б4, 95% ДІ Вільсона, точний парний критерій Макнемара p і фліпи +виправлено/-зламано відносно Бази), чистому MNIST (10k), 4 афінних доменах (4×10k) і 2 сліпих OOD-генераторах (1k спірографів + 1k шуму).',
          ],
        },
        {
          tag: '06 · ЧИСТОТА Й ВІДТВОРЮВАНІСТЬ',
          title: '4 бар’єри проти витоків і детерміноване повторення',
          bullets: [
            'Сувора хронологія: (1) R_test ніколи не потрапляє в промпти, крос-валідацію CWSR/+N/SGD чи навчання; (2) Етап A використовує 0 епох SGD і 0 градієнтних підказок; (3) Слоти 3–4 були зафіксовані ДО запуску CWSR (слот 5); (4) Етап B (Ріст +16, SGD) виконано суворо ПІСЛЯ завершення Етапу A.',
            'Повна відтворюваність: фіксовані сіди PRNG (спліт seed=42, аугментація 31000+ep·997, OOD 81000+ep·1301, сліпий тест 99911), клієнтський розрахунок Float32, жива перевірка SHA-256 для всіх 7 JSON ваг, лічильники FLOPs і пакетна перевірка користувацьких JSON.',
          ],
        },
      ],
      methodologyHeading: 'Хронологічна послідовність 7 експериментів',
      methodologySubtitle: 'Суворий двоетапний замок: Етап A (Моделі 1→2→3→4→5, нуль SGD) завершено й зафіксовано за SHA-256 суворо ДО запуску Етапу B (Моделі 6→7).',
      methodologySteps: [
        {
          step: '01 · Заморожена база (Слот 1 · Активний)',
          title: '1. Базова CNN (77 611 параметрів, seed = 42, 0 правок)',
          body: 'Сильна 11-класова базова мережа на прямих і спотворених цифрах (±58°) плюс OOD-каракулях Класу 10. Показує 96,71% на MNIST test і 88,8% на сліпому OOD, але падає до 10,4% (5/48) на відкладеному R_test, оскільки пунктирні рамки викликають хибне віднесення до Класу 10.',
        },
        {
          step: '02 · Автономна правка без SGD (Слот 2 · Активний)',
          title: '2. Правка ваг Gemini 4 Hydrogen (78 змінених синапсів W_head, 0 SGD)',
          body: 'Виконана автономно лише за контрастами активацій прямого проходу на R_train проти номінального реплею (без градієнтів втрат, без доступу до R_test). Підняла відкладений R_test із 10,4% до 56,3% (27/48, +23/-1, p = 2,98e-6) і покращила MNIST 10k до 97,39%, але знизила сліпий OOD до 52,9%.',
        },
        {
          step: '03 · Інтерактивний Раунд 1 (Слот 3 · Збережено недоторканим)',
          title: '3. Інтерактивна правка ваг Gemini 4 Hydrogen (Раунд 1: +30 правок поверх Слота 2, 97 усього, 0 SGD)',
          body: 'Збережено недоторканим для чесного порівняння раундів. У Раунді 1 підняв R_test до 60,4% (29/48, +25/-1, p = 8,05e-7), зберіг 96,29% чистого MNIST, відновив сліпий OOD до 57,7% (+4,8 в.п.; Replay OOD 83,1%), виправив жирний «0», OOD-літеру «П» та тонку «3», і зафіксував межу роздільності Conv1–Conv3.',
        },
        {
          step: '04 · Інтерактивний Раунд 2+ (Слот 4 · Новий лідер активний)',
          title: '4. Інтерактивна правка ваг Gemini 4 Hydrogen+ (Раунд 2+: +24 правки поверх Слота 3, 117 усього, 0 SGD)',
          body: 'Зібрано суворо ДО CWSR та SGD за аналізом нових скріншотів: прибрано перекіс Class 0 на j62/j65/j17, розблоковано голу кутасту «6» через j65/j84, підсилено OOD-детектори j15/j75/j87 при забороні хибного w7[61]+. Підняв R_train 48,8% → 76,8% (63/82) і відкладений R_test 60,4% → 68,8% (33/48, +28/-0, p = 7,45e-9; Б1 — 91%, Б3 — 67%, Б4 — 69%) за 96,29% MNIST і сліпого OOD 65,8% (+8,1 в.п.).',
        },
        {
          step: '05 · Замкнута математика нуль-простору (Слот 5 · Активний)',
          title: '5. Правка ваг CWSR (420 правок W_head, P_⊥ r_prin = 3/96, 0 SGD, 0,05с)',
          body: 'Запущено суворо ПІСЛЯ фіксації Слота 4: 2-фолд крос-валідація на R_train (n = 82) + val5k обрала ratio = 0,7, gamma = 150, boost = 4,0 (0 витоку R_test). Досягає 50,0% на R_test (24/48, +19/-0, p = 3,81e-6; Б4 — 62%) зі збереженням 95,87% MNIST і 85,7% сліпого OOD (98,0% шум OOD) за 52 мс.',
        },
        {
          step: '06–07 · Орієнтири Етапу B (Слоти 6 і 7 · Активні)',
          title: '6. Структурний ріст +16 на замороженій базі → 7. Повне донавчання (SGD / Adam)',
          body: 'Запущено суворо ПІСЛЯ фіксації Етапу A: 2-фолд крос-валідація на R_train + val5k обрала k=+16 (lr=0,005, 35 епох, 6,2с), давши 75,0% R_test (36/48, p=7,92e-9), 96,93% MNIST і 87,2% сліпого OOD при 12 480 змінених вагах; Слот 7 (lr=0,001, 10 епох, 62,9с, 68 971 змін. ваг) задав стелю 83,3% R_test (40/48, p=2,84e-9) і 97,01% MNIST, але просів до 81,6% сліпого OOD і 87,05% нахилу ±45°.',
        },
      ],
      rulesHeading: 'Правила розпізнавання й межі класів',
      ruleDigitsTitle: 'Поодинокі цифри 0–9',
      ruleDigitsDesc: 'Мережа класифікує рівно одну ізольовану цифру в кадрі: тонку, жирну, вузьку, сплюснуту, нуль із крапкою та європейську нахилену «1».',
      ruleTiltTitle: 'База й цілі вибірки R',
      ruleTiltDesc: 'Модель 1 (Базова CNN) із коробки охоплює нахил у межах ±58° і звичний почерк, тоді як Моделі 2–5 (Етап A) та Моделі 6–7 (Етап B) націлені на Repair Set R (відкладений R_test = 48).',
      ruleOutTitle: 'Клас 10 · Поза класом',
      ruleOutDesc: 'Двозначні числа (наприклад, «10»), геометричні фігури, квіти, літери й випадкові каракулі не належать до поодиноких цифр 0–9 і спрямовуються в Клас 10 («Поза класом»).',
      siteMapHeading: 'Навігація сайтом (6 розділів)',
      tabInspectDesc: 'Інтерактивне полотно 64×64 (Очистити, Повтор, Назад, Інверсія, Гумка, Олівець) із живим 11-класовим softmax, картами Conv1, сіткою ReLU, поясненням внесків синапсів і локальним збереженням із експортом JSON.',
      tabWeightsDesc: 'Прямий інспектор кожної ваги float32 у голові W_head (11 × hidden) активної моделі та всіх 16 ядер Conv1 3×3.',
      tabModelDesc: 'Динамічний паспорт вибраної моделі: кількість параметрів, ширина прихованого шару, точність по доменах, матриця помилок і перевірка SHA-256.',
      tabExperimentDesc: 'Фірмові вертикальні гістограми прогресу й бенчмарки на Repair Set R (R_test n = 48), Базова CNN проти Наївного контролю, метрики Класу 10 OOD, пакетний тест JSON і реєстр 7 слотів.',
      tabPaperDesc: 'Жива чернетка наукової статті (стилістика Zenodo / arXiv) із динамічними таблицями 7 моделей, експортом LaTeX (.tex) / Markdown, розбором синапсів і реєстром SHA-256.',
      tabAboutDesc: 'Ця сторінка: архітектура дослідження UNSEEN ENGINE × ATDIGIT, наукова специфікація для статті й грантів, хронологія 7 експериментів, карта сайту й посилання.',
      modelsHeading: 'Лінійка моделей у верхній панелі (1–7)',
      modelsSubtitle: 'Етап A (Слоти 1–5) та Етап B (6. Ріст +16, 7. Донавчання SGD) завершено й зафіксовано за SHA-256 (7/7 слотів).',
      linksHeading: 'Екосистема та посилання автора',
      websiteLabel: 'Лабораторія ATDIGIT — atdigit.tech',
      youtubeLabel: 'YouTube-канал ATDIGIT',
    },
  },
};
