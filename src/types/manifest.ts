export type Locale = 'en' | 'ru' | 'uk';

export type ExperimentClassId =
  | 'all'
  | 'reference'
  | 'classic'
  | 'expert'
  | 'cwsr'
  | 'interactive'
  | 'expand_ood';

export interface LocalizedText {
  en: string;
  ru: string;
  uk: string;
}

export interface SplitMetrics {
  n: number;
  correct: number;
  accuracy: number;
  wilson95: [number, number];
  loss: number;
  confusionMatrix: number[][];
}

export interface StateDiff {
  changedSynapsesW2?: Array<{
    classIdx: number;
    neuronIdx: number;
    w0: number;
    wNew: number;
    dW: number;
  }>;
  changedIndicesW1?: number[];
}

export interface NetworkStateEntry {
  id: string;
  slotOrder: number;
  experimentClass?: Exclude<ExperimentClassId, 'all'>;
  available: boolean;
  hiddenDim?: number;
  parameterCount?: number;
  labels: LocalizedText;
  method: LocalizedText | null;
  weightsFile: string | null;
  weightsSizeBytes: number | null;
  weightsSha256: string | null;
  changedWeightsCount: number | null;
  diff: StateDiff | null;
  cost: {
    wallTimeSeconds: number;
    hardware: string;
    runtime: string;
    trainFlopsEstimate: number;
    inferenceFlopsPerSample: number;
    peakMemoryBytes: number;
  } | null;
  domainMetrics?: {
    clean?: number;
    narrow?: number;
    squashed?: number;
    rot45?: number;
    thick?: number;
    rot90?: number;
    blindOod?: number;
  };
  metrics: {
    mnist_val: SplitMetrics | null;
    mnist_test: SplitMetrics | null;
    repair_R: (SplitMetrics & {
      perBlock?: Record<string, { n: number; correct: number; accuracy: number }>;
      flipsFixed?: number;
      flipsBroken?: number;
      mcnemarP?: number;
      rTrainAccuracy?: number;
      rTrainCorrect?: number;
      rTrainN?: number;
    }) | null;
    blind_B: SplitMetrics | null;
    fonts_F: SplitMetrics | null;
  } | null;
}

export interface DatasetFileRecord {
  description: string;
  source_url: string;
  gz_size_bytes: number;
  gz_sha256: string;
  raw_size_bytes: number;
  raw_sha256: string;
}

export interface EpochRecord {
  epoch: number;
  trainLoss: number;
  trainAcc: number;
  valLoss: number;
  valAcc: number;
}

export interface ModelManifest {
  schemaVersion: string;
  generatedAt: string;
  title: string;
  organization: string;
  dataset: {
    name: string;
    citation: string;
    canonicalUrl: string;
    mirrorUrl: string;
    inputDimensions: [number, number];
    numClasses: number;
    trainSplit: number;
    valSplit: number;
    testSplit: number;
    oodNote?: string;
    files: Record<string, DatasetFileRecord>;
  };
  model: {
    id: string;
    architecture: {
      type: string;
      layers: number[];
      hiddenActivation: string;
      outputActivation: string;
      parameterCount: number;
      breakdown: Record<string, number>;
      outputSynapses: number;
    };
    seed: number;
    trainingRecipe: {
      optimizer: string;
      learningRate: number;
      batchSize: number;
      weightDecay: number;
      maxEpochs: number;
      earlyStoppingPatience: number;
      bestEpoch: number;
      epochsExecuted: number;
      augmentation: string;
      normalization: string;
    };
    history: EpochRecord[];
    scripts: Record<string, string>;
  };
  states: NetworkStateEntry[];
}

export interface SavedSample {
  id: string;
  createdAt: string;
  stateId: string;
  trueLabel: number;
  predictedLabel: number;
  probabilities: number[];
  input64x64: number[];
}

export interface EvalSummary {
  n: number;
  correct: number;
  accuracy: number;
  wilson95: [number, number];
  loss: number;
  errorMeanConfidence: number;
  flipsFixed?: number;
  flipsBroken?: number;
  mcnemarP?: number;
}

export interface OodAucPair {
  auroc: number;
  fprAt95: number;
}

export interface RepairRModelSummary {
  id: string;
  slotOrder: number;
  weightsFile: string;
  hiddenDim: number;
  changedWeights: number;
  timeSec: number;
  rTrain: { n: number; correct: number; accuracy: number };
  rTest: {
    n: number;
    correct: number;
    accuracy: number;
    wilson95: [number, number];
    loss: number;
    flipsFixed?: number;
    flipsBroken?: number;
    mcnemarP?: number;
    perBlock: Record<string, { n: number; correct: number; accuracy: number }>;
  };
  mnistTest: {
    n: number;
    correct: number;
    accuracy: number;
    wilson95: [number, number];
    loss: number;
    flipsFixed?: number;
    flipsBroken?: number;
    mcnemarP?: number;
  };
  domainMetrics: {
    clean: number;
    narrow: number;
    squashed: number;
    rot45: number;
    thick: number;
    blindOod: number;
    noiseOod?: number;
  };
}

export interface ExperimentResultsV3 {
  schemaVersion: string;
  generatedAt: string;
  patientModel: {
    id: string;
    architecture: string;
    parameters: number;
    testCleanAccuracy: number;
    testCleanWilson95: [number, number];
  };
  naiveControlModel: {
    id: string;
    architecture: string;
    parameters: number;
    testCleanAccuracy: number;
  };
  runtime: {
    nodeVersion: string;
    cpuModel: string;
    totalWallTimeSeconds: number;
    peakRssBytes: number;
  };
  valTuning: {
    selectedA1Lr: number;
    selectedCwsr: {
      ratio: number;
      gamma: number;
      boost: number;
      score: number;
    };
  };
  naiveControlCurves: Record<string, EvalSummary>;
  referenceCurves: Record<string, EvalSummary>;
  rot90Challenge?: {
    baselineRot90Acc: number;
    A1: { changedWeights: number; timeSec: number; family: EvalSummary; clean: EvalSummary };
    A2: {
      changedWeights: number;
      timeSec: number;
      family: EvalSummary;
      clean: EvalSummary;
      narrowAccuracy?: number;
      squashedAccuracy?: number;
      rot45Accuracy?: number;
      blindScribbleRejectRate?: number;
    };
    A5b: { budget: number; changedWeights: number; timeSec: number; family: EvalSummary; clean: EvalSummary };
    cwsrTop50: {
      changedWeights: number;
      rPrin: number;
      timeMs: number;
      family: EvalSummary;
      clean: EvalSummary;
    };
    cwsrFullEq6: {
      changedWeights: number;
      rPrin: number;
      timeMs: number;
      family: EvalSummary;
      clean: EvalSummary;
      narrowAccuracy?: number;
      squashedAccuracy?: number;
      rot45Accuracy?: number;
      blindScribbleRejectRate: number;
    };
    a6Proto16: {
      addedHidden: number;
      addedParameters: number;
      timeSec: number;
      family: EvalSummary;
      clean: EvalSummary;
      narrowAccuracy?: number;
      squashedAccuracy?: number;
      rot45Accuracy?: number;
      blindScribbleRejectRate: number;
    };
  };
  repairRChallenge?: {
    stageStatus?: string;
    generatedAt: string;
    split: {
      totalSamples: number;
      rTrainCount: number;
      rTestCount: number;
      rTrainBreakdown: Record<string, number>;
      rTestBreakdown: Record<string, number>;
    };
    tuning: {
      sgd: { lr: number; epochs: number; cvAcc: number; valAcc: number } | null;
      cwsr: {
        ratio: number;
        gamma: number;
        boost: number;
        cvAcc: number;
        valAcc: number;
        score?: number;
        rPrin?: number;
        tailCount?: number;
        solveTimeMs?: number;
      } | null;
      llmDirect: {
        modelUsed: string;
        totalLatencyMs: number;
        changedWeights: number;
        gradientHintsUsed?: boolean;
        rounds: Array<{
          round: number;
          model: string;
          latencyMs: number;
          appliedEdits: number;
          rTrainAcc: number;
          valCleanAcc: number;
          strategySummary: string;
          mechanismExplanationRu?: string;
          tokens: number | null;
        }>;
      };
      llmInteractive?: {
        modelUsed: string;
        totalLatencyMs: number;
        changedWeights: number;
        editsVsSlot2?: number;
        gradientHintsUsed?: boolean;
        rounds: Array<{
          round: number;
          model: string;
          latencyMs: number;
          appliedEdits: number;
          rTrainAcc: number;
          valCleanAcc: number;
          strategySummary: string;
          mechanismExplanationRu?: string;
          tokens: number | null;
        }>;
      };
      llmInteractivePlus?: {
        modelUsed: string;
        totalLatencyMs: number;
        changedWeights: number;
        editsVsSlot3?: number;
        gradientHintsUsed?: boolean;
        rounds: Array<{
          round: number;
          model: string;
          latencyMs: number;
          appliedEdits: number;
          rTrainAcc: number;
          valCleanAcc: number;
          strategySummary: string;
          mechanismExplanationRu?: string;
          tokens: number | null;
        }>;
      };
      growth: { kAdd: number; lr: number; epochs: number; cvAcc: number; valAcc: number } | null;
    };
    models: Record<string, RepairRModelSummary>;
  };
  a8Ood: {
    calibrationSource: string;
    detectors: Array<{
      method: string;
      noise: OodAucPair;
      scribble: OodAucPair;
      blindScribble: OodAucPair;
      fashion: OodAucPair;
      top1Rejection?: {
        noise?: number;
        scribble?: number;
        blindScribble?: number;
        fashion?: number;
      };
    }>;
  };
}


