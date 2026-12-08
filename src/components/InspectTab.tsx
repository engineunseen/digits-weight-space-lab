import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Eraser,
  Pen,
  RotateCcw,
  Undo2,
  Redo2,
  Copy,
  Check,
  Trash2,
  Plus,
  Contrast,
  Download,
  Upload,
  Settings,
  Pin,
  PinOff,
  X,
  ChevronLeft,
  ChevronRight,
  Maximize2,
  Sparkles,
  MessageSquare,
  Send,
  ChevronDown,
  GripHorizontal,
  LocateFixed,
} from 'lucide-react';
import {
  CNN_NUM_CLASSES,
  CNN_OOD_CLASS,
  CnnInferenceResult,
  DecodedCnnWeights,
  runCnnInference,
} from '../lib/cnn64';
import {
  Preprocess64Result,
  preprocessGrayscaleTo64x64,
  rgbaImageDataToGrayscale,
} from '../lib/preprocess64';
import { Locale, SavedSample } from '../types/manifest';
import { nf, TranslationDict } from '../i18n/translations';

interface InspectTabProps {
  t: TranslationDict;
  locale: Locale;
  isDark: boolean;
  weights: DecodedCnnWeights;
  activeStateId: string;
  savedSamples: SavedSample[];
  onSaveSample: (sample: SavedSample) => void;
  onImportSamples: (samples: SavedSample[]) => void;
  onRemoveSample: (id: string) => void;
  onClearSamples: () => void;
}

const CANVAS_SIZE = 280;
const MAX_UNDO_STEPS = 25;
const GEMINI_CHAT_POS_KEY = 'atdigit_gemini_chat_pos_v1';
const COLLECT_PLAN_STORAGE_KEY = 'atdigit_collect_plan_v1';

type CollectBlockId = 'b1' | 'b2' | 'b3' | 'b4';

interface CollectSlotDef {
  id: string;
  blockId: CollectBlockId;
  label: number;
  variant: number;
  totalVariants: number;
}

interface CollectBlockDef {
  id: CollectBlockId;
  includeOod: boolean;
  slots: CollectSlotDef[];
}

function buildCollectBlockSlots(blockId: CollectBlockId, includeOod: boolean): CollectSlotDef[] {
  const slots: CollectSlotDef[] = [];
  if (includeOod) {
    slots.push({
      id: `${blockId}-ood-1`,
      blockId,
      label: CNN_OOD_CLASS,
      variant: 1,
      totalVariants: 1,
    });
  }
  for (let d = 0; d <= 9; d++) {
    for (let v = 1; v <= 3; v++) {
      slots.push({
        id: `${blockId}-${d}-${v}`,
        blockId,
        label: d,
        variant: v,
        totalVariants: 3,
      });
    }
  }
  return slots;
}

const COLLECT_BLOCKS: CollectBlockDef[] = [
  { id: 'b1', includeOod: true, slots: buildCollectBlockSlots('b1', true) },
  { id: 'b2', includeOod: true, slots: buildCollectBlockSlots('b2', true) },
  { id: 'b3', includeOod: true, slots: buildCollectBlockSlots('b3', true) },
  { id: 'b4', includeOod: false, slots: buildCollectBlockSlots('b4', false) },
];

const ALL_COLLECT_SLOTS: CollectSlotDef[] = COLLECT_BLOCKS.flatMap((b) => b.slots);

function clampChatPosition(x: number, y: number, width: number, height: number) {
  const pad = 12;
  const maxX = Math.max(pad, window.innerWidth - width - pad);
  const maxY = Math.max(pad, window.innerHeight - height - pad);
  return {
    x: Math.round(Math.min(Math.max(pad, x), maxX)),
    y: Math.round(Math.min(Math.max(pad, y), maxY)),
  };
}

type RulerMode = 'free' | 'ortho' | 'diag';
type LineStyle = 'solid' | 'dashed';
type DashDensity = 1 | 2 | 3 | 4;
type InkBrightness = 1 | 0.55 | 0.25;

interface GeminiOpinionResult {
  model: string;
  predictedClass: number;
  probabilities: number[];
  reasoning: string;
  latencyMs: number;
  usage: {
    promptTokens: number | null;
    candidatesTokens: number | null;
    totalTokens: number | null;
  };
  signature: string;
}

interface GeminiChatEntry {
  id: string;
  pixels: number[];
  cnnModelId: string;
  cnnTop1: number;
  cnnConfidence: number;
  timestamp: string;
  status: 'loading' | 'done' | 'error';
  result?: GeminiOpinionResult;
  error?: string;
}

function computeInputSignature(pixels: ArrayLike<number>): string {
  let hash = 2166136261;
  for (let i = 0; i < pixels.length; i += 4) {
    const q = Math.round((pixels[i] ?? 0) * 31);
    hash ^= q;
    hash = Math.imul(hash, 16777619);
  }
  return (hash >>> 0).toString(16);
}

type GeminiModelChoice = 'gemini-4-hydrogen' | 'gemini-3.1-flash-lite';

async function requestGeminiDigitClassification(
  pixels: ArrayLike<number>,
  locale: Locale,
  htmlErrorMessage: string,
  timeoutErrorMessage: string,
  signature: string,
  model: GeminiModelChoice = 'gemini-4-hydrogen'
): Promise<GeminiOpinionResult> {
  const imageBase64 = encodePixels64ToPngBase64(pixels);
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), 34000);
  let resp: Response;
  try {
    resp = await fetch('/api/gemini/classify-digit', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ imageBase64, locale, model }),
      signal: controller.signal,
    });
  } catch (err) {
    window.clearTimeout(timer);
    if (err instanceof Error && err.name === 'AbortError') {
      throw new Error(timeoutErrorMessage);
    }
    throw err;
  }
  let rawText: string;
  try {
    rawText = await resp.text();
  } catch (err) {
    if (err instanceof Error && err.name === 'AbortError') {
      throw new Error(timeoutErrorMessage);
    }
    throw err;
  } finally {
    window.clearTimeout(timer);
  }

  const trimmed = rawText.trimStart();
  if (trimmed.startsWith('<')) {
    throw new Error(htmlErrorMessage);
  }
  let data: {
    error?: string;
    model?: string;
    predictedClass?: number;
    probabilities?: number[];
    reasoning?: string;
    latencyMs?: number;
    usage?: {
      promptTokens?: number | null;
      candidatesTokens?: number | null;
      totalTokens?: number | null;
    };
  } | null = null;
  try {
    data = trimmed ? JSON.parse(trimmed) : null;
  } catch {
    throw new Error(`HTTP ${resp.status}: Invalid JSON response from server`);
  }
  if (!resp.ok) {
    throw new Error(typeof data?.error === 'string' ? data.error : `HTTP ${resp.status}`);
  }
  return {
    model: data?.model ?? model,
    predictedClass: typeof data?.predictedClass === 'number' ? data.predictedClass : CNN_OOD_CLASS,
    probabilities: Array.isArray(data?.probabilities) ? data.probabilities : [],
    reasoning: typeof data?.reasoning === 'string' ? data.reasoning : '',
    latencyMs: typeof data?.latencyMs === 'number' ? data.latencyMs : 0,
    usage: {
      promptTokens: data?.usage?.promptTokens ?? null,
      candidatesTokens: data?.usage?.candidatesTokens ?? null,
      totalTokens: data?.usage?.totalTokens ?? null,
    },
    signature,
  };
}

function encodePixels64ToPngBase64(pixels: ArrayLike<number>): string {
  const small = document.createElement('canvas');
  small.width = 64;
  small.height = 64;
  const sCtx = small.getContext('2d');
  if (!sCtx) return '';
  const img = sCtx.createImageData(64, 64);
  for (let i = 0; i < 4096; i++) {
    const v = Math.round(Math.min(1, Math.max(0, pixels[i] ?? 0)) * 255);
    img.data[i * 4] = v;
    img.data[i * 4 + 1] = v;
    img.data[i * 4 + 2] = v;
    img.data[i * 4 + 3] = 255;
  }
  sCtx.putImageData(img, 0, 0);

  const up = document.createElement('canvas');
  up.width = 256;
  up.height = 256;
  const uCtx = up.getContext('2d');
  if (!uCtx) return small.toDataURL('image/png').split(',')[1] ?? '';
  uCtx.imageSmoothingEnabled = false;
  uCtx.drawImage(small, 0, 0, 256, 256);
  return up.toDataURL('image/png').split(',')[1] ?? '';
}

function normalizeDiagAngle(deg: number): number {
  let a = ((deg + 90) % 180 + 180) % 180 - 90;
  if (a <= -90) a += 180;
  return Math.round(a);
}

function normalizeAngleDelta(delta: number): number {
  let d = ((delta + 180) % 360 + 360) % 360 - 180;
  if (d <= -180) d += 360;
  return d;
}

function getDiagAxesFromAngle(angleDeg: number, dualAxis: boolean): number[] {
  if (!dualAxis) return [angleDeg];
  const opp = normalizeDiagAngle(-angleDeg);
  return opp === angleDeg ? [angleDeg] : [angleDeg, opp];
}

function snapPointByRuler(
  anchor: { x: number; y: number },
  pt: { x: number; y: number },
  mode: RulerMode,
  diagAngleDeg: number,
  diagDualAxis: boolean
): { snapped: { x: number; y: number }; angleDeg: number } {
  const dx = pt.x - anchor.x;
  const dy = pt.y - anchor.y;
  if (Math.hypot(dx, dy) < 2) {
    return { snapped: pt, angleDeg: 0 };
  }
  const axesDeg =
    mode === 'ortho' ? [0, 90] : getDiagAxesFromAngle(diagAngleDeg, diagDualAxis);
  let bestProj = 0;
  let bestAbsProj = -1;
  let bestUx = 1;
  let bestUy = 0;
  let bestDeg = axesDeg[0];
  for (const deg of axesDeg) {
    const rad = (deg * Math.PI) / 180;
    const ux = Math.cos(rad);
    const uy = Math.sin(rad);
    const proj = dx * ux + dy * uy;
    const absProj = Math.abs(proj);
    if (absProj > bestAbsProj) {
      bestAbsProj = absProj;
      bestProj = proj;
      bestUx = ux;
      bestUy = uy;
      bestDeg = deg;
    }
  }
  return {
    snapped: {
      x: anchor.x + bestProj * bestUx,
      y: anchor.y + bestProj * bestUy,
    },
    angleDeg: bestDeg,
  };
}

function Pixel64Canvas({
  pixels,
  className,
}: {
  pixels: number[];
  className?: string;
}) {
  const ref = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const img = ctx.createImageData(64, 64);
    for (let i = 0; i < 4096; i++) {
      const v = Math.round(Math.min(1, Math.max(0, pixels[i] ?? 0)) * 255);
      img.data[i * 4] = v;
      img.data[i * 4 + 1] = v;
      img.data[i * 4 + 2] = v;
      img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, [pixels]);

  return (
    <canvas
      ref={ref}
      width={64}
      height={64}
      className={className}
      style={{ imageRendering: 'pixelated' }}
    />
  );
}

function MiniInputThumb({ pixels }: { pixels: number[] }) {
  return (
    <Pixel64Canvas
      pixels={pixels}
      className="w-12 h-12 shrink-0 border border-zinc-400 dark:border-zinc-600 bg-black"
    />
  );
}

const Conv1MapThumb: React.FC<{
  index: number;
  map32x32: Float32Array;
  hasData: boolean;
}> = ({ index, map32x32, hasData }) => {
  const ref = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const img = ctx.createImageData(32, 32);
    let maxV = 0;
    if (hasData) {
      for (let i = 0; i < 1024; i++) {
        if (map32x32[i] > maxV) maxV = map32x32[i];
      }
    }
    const scale = maxV > 1e-6 ? 1 / maxV : 0;
    for (let i = 0; i < 1024; i++) {
      const v = hasData ? Math.round(Math.min(1, map32x32[i] * scale) * 255) : 0;
      img.data[i * 4] = v;
      img.data[i * 4 + 1] = v;
      img.data[i * 4 + 2] = v;
      img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, [map32x32, hasData]);

  return (
    <div className="border border-zinc-300 dark:border-zinc-600 p-1 bg-zinc-50 dark:bg-[#13151a]">
      <canvas
        ref={ref}
        width={32}
        height={32}
        className="w-full aspect-square bg-black block"
        style={{ imageRendering: 'pixelated' }}
      />
      <div className="mt-1 text-[10px] font-mono-tabular text-zinc-500 dark:text-zinc-400 text-center">
        c{index}
      </div>
    </div>
  );
};

export const InspectTab: React.FC<InspectTabProps> = ({
  t,
  locale,
  isDark,
  weights,
  activeStateId,
  savedSamples,
  onSaveSample,
  onImportSamples,
  onRemoveSample,
  onClearSamples,
}) => {
  const displayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const strokeCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const preview64Ref = useRef<HTMLCanvasElement | null>(null);
  const isDrawingRef = useRef(false);
  const lastPointRef = useRef<{ x: number; y: number } | null>(null);
  const lastMidPointRef = useRef<{ x: number; y: number } | null>(null);
  const dragAnchorRef = useRef<{ x: number; y: number } | null>(null);
  const dragBaseImageRef = useRef<ImageData | null>(null);
  const freePointsRef = useRef<Array<{ x: number; y: number }>>([]);
  const activeGuideRef = useRef<{
    anchor: { x: number; y: number };
    angleDeg: number;
  } | null>(null);
  const templateSnapshotRef = useRef<ImageData | null>(null);
  const undoStackRef = useRef<ImageData[]>([]);
  const redoStackRef = useRef<ImageData[]>([]);
  const rafPendingRef = useRef<number | null>(null);

  const [tool, setTool] = useState<'draw' | 'erase'>('draw');
  const [cursorMode, setCursorMode] = useState<'circle' | 'crosshair'>('circle');
  const [rulerMode, setRulerMode] = useState<RulerMode>('free');
  const [diagAngleDeg, setDiagAngleDeg] = useState<number>(-45);
  const [diagDualAxis, setDiagDualAxis] = useState<boolean>(false);
  const [showDiagMenu, setShowDiagMenu] = useState<boolean>(false);
  const [isRotatingDiag, setIsRotatingDiag] = useState<boolean>(false);
  const diagRotateRef = useRef<{
    startPointerAngle: number | null;
    startDiagAngle: number;
    lastX: number;
    lastY: number;
    moved: boolean;
  } | null>(null);
  const [rightPanelTab, setRightPanelTab] = useState<'probs' | 'collect'>('probs');
  const [collectSlotSamples, setCollectSlotSamples] = useState<Record<string, string>>(() => {
    try {
      const raw = window.localStorage.getItem(COLLECT_PLAN_STORAGE_KEY);
      if (!raw) return {};
      const parsed = JSON.parse(raw) as unknown;
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
        const clean: Record<string, string> = {};
        for (const [k, v] of Object.entries(parsed as Record<string, unknown>)) {
          if (typeof v === 'string' && v.length > 0) clean[k] = v;
        }
        return clean;
      }
    } catch {
      // ignore storage read issues
    }
    return {};
  });
  const [activeCollectBlockId, setActiveCollectBlockId] = useState<CollectBlockId>(() => {
    try {
      const raw = window.localStorage.getItem(COLLECT_PLAN_STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw) as Record<string, unknown>;
        const firstPending = ALL_COLLECT_SLOTS.find((s) => typeof parsed?.[s.id] !== 'string');
        if (firstPending) return firstPending.blockId;
      }
    } catch {
      // ignore
    }
    return 'b1';
  });
  const [activeCollectSlotId, setActiveCollectSlotId] = useState<string>(() => {
    try {
      const raw = window.localStorage.getItem(COLLECT_PLAN_STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw) as Record<string, unknown>;
        const firstPending = ALL_COLLECT_SLOTS.find((s) => typeof parsed?.[s.id] !== 'string');
        if (firstPending) return firstPending.id;
      }
    } catch {
      // ignore
    }
    return ALL_COLLECT_SLOTS[0].id;
  });
  const [confirmingResetPlan, setConfirmingResetPlan] = useState<boolean>(false);
  const [uploadingRepairSet, setUploadingRepairSet] = useState<boolean>(false);
  const [serverSyncInfo, setServerSyncInfo] = useState<{
    count: number;
    mismatches: number;
    savedAt: string | null;
  } | null>(null);
  const [serverSyncError, setServerSyncError] = useState<string | null>(null);
  const [lineStyle, setLineStyle] = useState<LineStyle>('solid');
  const [dashDensity, setDashDensity] = useState<DashDensity>(2);
  const [inkBrightness, setInkBrightness] = useState<InkBrightness>(1);
  const [hasPinnedTemplate, setHasPinnedTemplate] = useState<boolean>(false);
  const [inspectedSampleIdx, setInspectedSampleIdx] = useState<number | null>(null);
  const [chatOpen, setChatOpen] = useState<boolean>(false);
  const [geminiModel, setGeminiModel] = useState<GeminiModelChoice>('gemini-4-hydrogen');
  const [geminiChatHistory, setGeminiChatHistory] = useState<GeminiChatEntry[]>([]);
  const [geminiLoading, setGeminiLoading] = useState<boolean>(false);
  const chatEndRef = useRef<HTMLDivElement | null>(null);
  const chatBoxRef = useRef<HTMLDivElement | null>(null);
  const dragCleanupRef = useRef<(() => void) | null>(null);
  const [isDraggingChat, setIsDraggingChat] = useState<boolean>(false);
  const [chatPos, setChatPos] = useState<{ x: number; y: number } | null>(() => {
    try {
      const raw = window.localStorage.getItem(GEMINI_CHAT_POS_KEY);
      if (!raw) return null;
      const parsed = JSON.parse(raw) as { x?: unknown; y?: unknown };
      if (
        typeof parsed?.x === 'number' &&
        Number.isFinite(parsed.x) &&
        typeof parsed?.y === 'number' &&
        Number.isFinite(parsed.y)
      ) {
        return { x: parsed.x, y: parsed.y };
      }
    } catch {
      // ignore storage read issues
    }
    return null;
  });
  const [hoverCssPos, setHoverCssPos] = useState<{
    x: number;
    y: number;
    displayWidth: number;
  } | null>(null);
  const [strokeWidth, setStrokeWidth] = useState<number>(18);
  const [undoDepth, setUndoDepth] = useState<number>(0);
  const [redoDepth, setRedoDepth] = useState<number>(0);
  const [prepResult, setPrepResult] = useState<Preprocess64Result>(() => ({
    input64x64: new Float32Array(4096),
    isEmpty: true,
    belowMinStroke: false,
    polarityInverted: false,
    activePixels: 0,
    totalMass: 0,
    bbox: null,
    targetSize: null,
    centerOfMass: null,
  }));
  const [selectedClass, setSelectedClass] = useState<number | null>(null);
  const [selectedHiddenIdx, setSelectedHiddenIdx] = useState<number | null>(null);
  const [trueLabel, setTrueLabel] = useState<number>(0);
  const [copied, setCopied] = useState<boolean>(false);
  const [savedFlash, setSavedFlash] = useState<boolean>(false);
  const [confirmingClearAll, setConfirmingClearAll] = useState<boolean>(false);
  const [confirmingRemoveId, setConfirmingRemoveId] = useState<string | null>(null);
  const [importError, setImportError] = useState<string | null>(null);
  const [importNotice, setImportNotice] = useState<string | null>(null);
  const importInputRef = useRef<HTMLInputElement | null>(null);

  const ensureStrokeCanvas = useCallback(() => {
    if (!strokeCanvasRef.current) {
      const c = document.createElement('canvas');
      c.width = CANVAS_SIZE;
      c.height = CANVAS_SIZE;
      const ctx = c.getContext('2d', { willReadFrequently: true });
      if (ctx) {
        ctx.fillStyle = '#000000';
        ctx.fillRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
      }
      strokeCanvasRef.current = c;
    }
    return strokeCanvasRef.current;
  }, []);

  const syncDisplayFromStroke = useCallback(() => {
    const strokeCanvas = ensureStrokeCanvas();
    const displayCanvas = displayCanvasRef.current;
    if (!displayCanvas) return;
    const dpr = Math.max(1, window.devicePixelRatio || 1);
    const targetPx = Math.round(CANVAS_SIZE * dpr);
    if (displayCanvas.width !== targetPx || displayCanvas.height !== targetPx) {
      displayCanvas.width = targetPx;
      displayCanvas.height = targetPx;
    }
    const ctx = displayCanvas.getContext('2d');
    if (!ctx) return;
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(strokeCanvas, 0, 0, targetPx, targetPx);

    ctx.strokeStyle = isDark ? 'rgba(255,255,255,0.14)' : 'rgba(255,255,255,0.16)';
    ctx.lineWidth = Math.max(1, dpr);
    ctx.beginPath();
    ctx.moveTo(targetPx / 2, 0);
    ctx.lineTo(targetPx / 2, targetPx);
    ctx.moveTo(0, targetPx / 2);
    ctx.lineTo(targetPx, targetPx / 2);
    ctx.stroke();

    // Parallel diagonal ruled stripes overlay (visual only, never sent to CNN)
    if (rulerMode === 'diag' || showDiagMenu) {
      const axes = getDiagAxesFromAngle(diagAngleDeg, diagDualAxis);
      const step = 28 * dpr;
      const half = targetPx / 2;
      const span = targetPx * 1.8;
      axes.forEach((deg, axisIdx) => {
        const rad = (deg * Math.PI) / 180;
        const ux = Math.cos(rad);
        const uy = Math.sin(rad);
        const nx = -uy;
        const ny = ux;
        const isPrimary = axisIdx === 0;
        ctx.save();
        ctx.lineWidth = isPrimary ? Math.max(1, dpr) : Math.max(1, 0.85 * dpr);
        if (!isPrimary) {
          ctx.setLineDash([4 * dpr, 4 * dpr]);
        } else {
          ctx.setLineDash([]);
        }
        const maxOffset = Math.ceil(targetPx * 0.9 / step);
        for (let k = -maxOffset; k <= maxOffset; k++) {
          const ox = half + k * step * nx;
          const oy = half + k * step * ny;
          if (showDiagMenu) {
            ctx.strokeStyle =
              k === 0
                ? 'rgba(240, 64, 42, 0.88)'
                : isPrimary
                ? 'rgba(240, 64, 42, 0.45)'
                : 'rgba(255, 255, 255, 0.25)';
          } else {
            ctx.strokeStyle =
              k === 0
                ? 'rgba(240, 64, 42, 0.40)'
                : isPrimary
                ? 'rgba(240, 64, 42, 0.22)'
                : 'rgba(255, 255, 255, 0.14)';
          }
          ctx.beginPath();
          ctx.moveTo(ox - span * ux, oy - span * uy);
          ctx.lineTo(ox + span * ux, oy + span * uy);
          ctx.stroke();
        }
        ctx.restore();
      });
    }

    const guide = activeGuideRef.current;
    if (guide) {
      const rad = (guide.angleDeg * Math.PI) / 180;
      const ux = Math.cos(rad);
      const uy = Math.sin(rad);
      const ax = (guide.anchor.x / CANVAS_SIZE) * targetPx;
      const ay = (guide.anchor.y / CANVAS_SIZE) * targetPx;
      const span = targetPx * 1.6;
      ctx.strokeStyle = 'rgba(240, 64, 42, 0.72)';
      ctx.lineWidth = Math.max(1.25, 1.25 * dpr);
      ctx.setLineDash([4 * dpr, 4 * dpr]);
      ctx.beginPath();
      ctx.moveTo(ax - span * ux, ay - span * uy);
      ctx.lineTo(ax + span * ux, ay + span * uy);
      ctx.stroke();
    }

    ctx.restore();
  }, [ensureStrokeCanvas, isDark, rulerMode, showDiagMenu, diagAngleDeg, diagDualAxis]);

  const updatePreprocess = useCallback(() => {
    const strokeCanvas = ensureStrokeCanvas();
    const ctx = strokeCanvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;
    const imgData = ctx.getImageData(0, 0, CANVAS_SIZE, CANVAS_SIZE);
    const gray = rgbaImageDataToGrayscale(imgData.data);
    const res = preprocessGrayscaleTo64x64(gray, CANVAS_SIZE, CANVAS_SIZE);
    setPrepResult(res);
  }, [ensureStrokeCanvas]);

  const schedulePreprocess = useCallback(() => {
    if (rafPendingRef.current !== null) return;
    rafPendingRef.current = window.requestAnimationFrame(() => {
      rafPendingRef.current = null;
      updatePreprocess();
    });
  }, [updatePreprocess]);

  useEffect(() => {
    return () => {
      if (rafPendingRef.current !== null) {
        window.cancelAnimationFrame(rafPendingRef.current);
      }
    };
  }, []);

  useEffect(() => {
    ensureStrokeCanvas();
    syncDisplayFromStroke();
  }, [ensureStrokeCanvas, syncDisplayFromStroke, isDark]);

  const pushUndoSnapshot = useCallback(() => {
    const strokeCanvas = ensureStrokeCanvas();
    const ctx = strokeCanvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;
    const snapshot = ctx.getImageData(0, 0, CANVAS_SIZE, CANVAS_SIZE);
    const stack = undoStackRef.current;
    stack.push(snapshot);
    if (stack.length > MAX_UNDO_STEPS) {
      stack.shift();
    }
    setUndoDepth(stack.length);
    if (redoStackRef.current.length > 0) {
      redoStackRef.current = [];
      setRedoDepth(0);
    }
  }, [ensureStrokeCanvas]);

  const handleUndo = useCallback(() => {
    const stack = undoStackRef.current;
    if (stack.length === 0) return;
    const strokeCanvas = ensureStrokeCanvas();
    const ctx = strokeCanvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;
    const current = ctx.getImageData(0, 0, CANVAS_SIZE, CANVAS_SIZE);
    const rStack = redoStackRef.current;
    rStack.push(current);
    if (rStack.length > MAX_UNDO_STEPS) rStack.shift();
    setRedoDepth(rStack.length);

    const prev = stack.pop()!;
    setUndoDepth(stack.length);
    ctx.putImageData(prev, 0, 0);
    syncDisplayFromStroke();
    updatePreprocess();
  }, [ensureStrokeCanvas, syncDisplayFromStroke, updatePreprocess]);

  const handleRedo = useCallback(() => {
    const rStack = redoStackRef.current;
    if (rStack.length === 0) return;
    const strokeCanvas = ensureStrokeCanvas();
    const ctx = strokeCanvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;
    const current = ctx.getImageData(0, 0, CANVAS_SIZE, CANVAS_SIZE);
    const uStack = undoStackRef.current;
    uStack.push(current);
    if (uStack.length > MAX_UNDO_STEPS) uStack.shift();
    setUndoDepth(uStack.length);

    const next = rStack.pop()!;
    setRedoDepth(rStack.length);
    ctx.putImageData(next, 0, 0);
    syncDisplayFromStroke();
    updatePreprocess();
  }, [ensureStrokeCanvas, syncDisplayFromStroke, updatePreprocess]);

  useEffect(() => {
    if (inspectedSampleIdx === null) return;
    if (savedSamples.length === 0) {
      setInspectedSampleIdx(null);
    } else if (inspectedSampleIdx >= savedSamples.length) {
      setInspectedSampleIdx(savedSamples.length - 1);
    }
  }, [savedSamples.length, inspectedSampleIdx]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (inspectedSampleIdx !== null) {
        if (e.key === 'Escape') {
          e.preventDefault();
          setInspectedSampleIdx(null);
          return;
        }
        if (e.key === 'ArrowLeft') {
          e.preventDefault();
          setInspectedSampleIdx((prev) =>
            prev !== null && prev > 0 ? prev - 1 : prev
          );
          return;
        }
        if (e.key === 'ArrowRight') {
          e.preventDefault();
          setInspectedSampleIdx((prev) =>
            prev !== null && prev < savedSamples.length - 1 ? prev + 1 : prev
          );
          return;
        }
      }
      if (e.key === 'CapsLock') {
        setCursorMode((prev) => (prev === 'circle' ? 'crosshair' : 'circle'));
        return;
      }
      const activeTag = (document.activeElement as HTMLElement | null)?.tagName;
      const isTextInput =
        activeTag === 'INPUT' || activeTag === 'TEXTAREA' || activeTag === 'SELECT';
      if (!e.ctrlKey && !e.metaKey && !e.altKey && !isTextInput && inspectedSampleIdx === null) {
        if (e.key === '[' || e.key === '-' || e.key === '_') {
          e.preventDefault();
          setStrokeWidth((w) => Math.max(3, w - 2));
          return;
        }
        if (e.key === ']' || e.key === '=' || e.key === '+') {
          e.preventDefault();
          setStrokeWidth((w) => Math.min(32, w + 2));
          return;
        }
      }
      if (!(e.ctrlKey || e.metaKey)) return;
      const key = e.key.toLowerCase();
      if (key === 'z' && !e.shiftKey) {
        if (undoStackRef.current.length > 0) {
          e.preventDefault();
          handleUndo();
        }
      } else if (key === 'y' || (key === 'z' && e.shiftKey)) {
        if (redoStackRef.current.length > 0) {
          e.preventDefault();
          handleRedo();
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [handleUndo, handleRedo, inspectedSampleIdx, savedSamples.length]);

  useEffect(() => {
    const canvas = preview64Ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const img = ctx.createImageData(64, 64);
    for (let i = 0; i < 4096; i++) {
      const v = Math.round(Math.min(1, Math.max(0, prepResult.input64x64[i])) * 255);
      img.data[i * 4] = v;
      img.data[i * 4 + 1] = v;
      img.data[i * 4 + 2] = v;
      img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, [prepResult]);

  const inference: CnnInferenceResult | null = useMemo(() => {
    if (prepResult.isEmpty) return null;
    return runCnnInference(prepResult.input64x64, weights);
  }, [prepResult, weights]);

  const explainedClass = useMemo(() => {
    if (!inference) return 0;
    return selectedClass !== null ? selectedClass : inference.top1;
  }, [inference, selectedClass]);

  const topContributions = useMemo(() => {
    if (!inference) return [];
    return inference.getClassContributions(explainedClass);
  }, [inference, explainedClass]);

  const maxHiddenAct = useMemo(() => {
    if (!inference) return 1;
    let m = 0;
    for (let i = 0; i < weights.hiddenDim; i++) {
      if (inference.hiddenActivations[i] > m) m = inference.hiddenActivations[i];
    }
    return m > 0 ? m : 1;
  }, [inference, weights.hiddenDim]);

  const maxAbsContrib = useMemo(() => {
    let m = 0;
    for (const c of topContributions) {
      if (Math.abs(c.contribution) > m) m = Math.abs(c.contribution);
    }
    return m > 0 ? m : 1;
  }, [topContributions]);

  const conv1SliceList = useMemo(() => {
    const slices: Float32Array[] = [];
    for (let c = 0; c < weights.c1Channels; c++) {
      if (inference) {
        slices.push(inference.conv1Maps.subarray(c * 1024, (c + 1) * 1024));
      } else {
        slices.push(new Float32Array(1024));
      }
    }
    return slices;
  }, [inference, weights.c1Channels]);

  const getPointerPos = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const scaleX = CANVAS_SIZE / rect.width;
    const scaleY = CANVAS_SIZE / rect.height;
    return {
      x: (e.clientX - rect.left) * scaleX,
      y: (e.clientY - rect.top) * scaleY,
    };
  };

  const getCoalescedPointerPositions = (
    e: React.PointerEvent<HTMLCanvasElement>
  ): Array<{ x: number; y: number }> => {
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return [getPointerPos(e)];
    const scaleX = CANVAS_SIZE / rect.width;
    const scaleY = CANVAS_SIZE / rect.height;
    const native = e.nativeEvent as PointerEvent;
    const coalesced =
      typeof native.getCoalescedEvents === 'function' ? native.getCoalescedEvents() : null;
    if (coalesced && coalesced.length > 0) {
      return coalesced.map((ce) => ({
        x: (ce.clientX - rect.left) * scaleX,
        y: (ce.clientY - rect.top) * scaleY,
      }));
    }
    return [
      {
        x: (e.clientX - rect.left) * scaleX,
        y: (e.clientY - rect.top) * scaleY,
      },
    ];
  };

  const getActiveStrokeColor = () => {
    if (tool === 'erase') return '#000000';
    if (inkBrightness === 1) return '#FFFFFF';
    if (inkBrightness === 0.55) return '#8C8C8C';
    return '#404040';
  };

  const getDashPattern = () => {
    const baseUnit = Math.max(11, strokeWidth);
    const dashMult =
      dashDensity === 1 ? 0.9 : dashDensity === 2 ? 1.9 : dashDensity === 3 ? 2.9 : 4.0;
    const gapMult =
      dashDensity === 1 ? 0.78 : dashDensity === 2 ? 1.65 : dashDensity === 3 ? 2.5 : 3.4;
    return [Math.round(baseUnit * dashMult), Math.round(baseUnit * gapMult)];
  };

  useEffect(() => {
    if (chatOpen && geminiChatHistory.length > 0) {
      chatEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
  }, [geminiChatHistory, chatOpen]);

  useEffect(() => {
    if (!chatOpen || chatPos === null) return;
    const clampCurrent = () => {
      const box = chatBoxRef.current;
      if (!box) return;
      const rect = box.getBoundingClientRect();
      const clamped = clampChatPosition(chatPos.x, chatPos.y, rect.width, rect.height);
      if (clamped.x !== chatPos.x || clamped.y !== chatPos.y) {
        setChatPos(clamped);
      }
    };
    clampCurrent();
    window.addEventListener('resize', clampCurrent);
    return () => window.removeEventListener('resize', clampCurrent);
  }, [chatOpen, chatPos, geminiChatHistory.length, geminiLoading]);

  useEffect(() => {
    return () => {
      dragCleanupRef.current?.();
    };
  }, []);

  const handleResetChatPosition = () => {
    setChatPos(null);
    try {
      window.localStorage.removeItem(GEMINI_CHAT_POS_KEY);
    } catch {
      // ignore storage issues
    }
  };

  const handleChatHeaderPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    if ((e.target as HTMLElement).closest('button')) return;
    const box = chatBoxRef.current;
    if (!box) return;
    e.preventDefault();
    dragCleanupRef.current?.();

    const rect = box.getBoundingClientRect();
    const originX = rect.left;
    const originY = rect.top;
    const boxW = rect.width;
    const boxH = rect.height;
    const startX = e.clientX;
    const startY = e.clientY;
    let latestPos = clampChatPosition(originX, originY, boxW, boxH);

    setChatPos(latestPos);
    setIsDraggingChat(true);

    const onMove = (ev: PointerEvent) => {
      latestPos = clampChatPosition(
        originX + (ev.clientX - startX),
        originY + (ev.clientY - startY),
        boxW,
        boxH
      );
      setChatPos(latestPos);
    };

    const cleanup = () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onEnd);
      window.removeEventListener('pointercancel', onEnd);
      dragCleanupRef.current = null;
    };

    const onEnd = () => {
      cleanup();
      setIsDraggingChat(false);
      try {
        window.localStorage.setItem(GEMINI_CHAT_POS_KEY, JSON.stringify(latestPos));
      } catch {
        // ignore storage issues
      }
    };

    dragCleanupRef.current = cleanup;
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onEnd);
    window.addEventListener('pointercancel', onEnd);
  };

  const runGeminiQueryWithSnapshot = async (
    pixelsSnapshot: number[],
    cnnModelId: string,
    cnnTop1: number,
    cnnConfidence: number,
    modelChoice: GeminiModelChoice
  ) => {
    if (geminiLoading) return;
    setChatOpen(true);
    setGeminiLoading(true);
    const sig = computeInputSignature(pixelsSnapshot);
    const entryId = `gem_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
    const timestamp = new Date().toLocaleTimeString(
      locale === 'ru' ? 'ru-RU' : locale === 'uk' ? 'uk-UA' : 'en-US',
      { hour: '2-digit', minute: '2-digit', second: '2-digit' }
    );
    const pendingEntry: GeminiChatEntry = {
      id: entryId,
      pixels: pixelsSnapshot,
      cnnModelId,
      cnnTop1,
      cnnConfidence,
      timestamp,
      status: 'loading',
    };
    setGeminiChatHistory((prev) => [...prev.slice(-19), pendingEntry]);

    try {
      const result = await requestGeminiDigitClassification(
        pixelsSnapshot,
        locale,
        t.inspect.geminiHtmlError,
        t.inspect.geminiTimeoutError,
        sig,
        modelChoice
      );
      setGeminiChatHistory((prev) =>
        prev.map((item) =>
          item.id === entryId ? { ...item, status: 'done', result } : item
        )
      );
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Gemini request failed';
      setGeminiChatHistory((prev) =>
        prev.map((item) =>
          item.id === entryId ? { ...item, status: 'error', error: message } : item
        )
      );
    } finally {
      setGeminiLoading(false);
    }
  };

  const handleQueryGemini = async () => {
    if (prepResult.isEmpty || geminiLoading || !inference) return;
    await runGeminiQueryWithSnapshot(
      Array.from(prepResult.input64x64),
      activeStateId,
      inference.top1,
      inference.confidence,
      geminiModel
    );
  };

  const paintSegment = (
    from: { x: number; y: number },
    to: { x: number; y: number },
    syncNow = true
  ) => {
    const strokeCanvas = ensureStrokeCanvas();
    const ctx = strokeCanvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;
    ctx.save();
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.lineWidth = strokeWidth;
    ctx.strokeStyle = getActiveStrokeColor();
    ctx.beginPath();
    ctx.moveTo(from.x, from.y);
    if (from.x === to.x && from.y === to.y) {
      ctx.lineTo(to.x + 0.01, to.y + 0.01);
    } else {
      ctx.lineTo(to.x, to.y);
    }
    ctx.stroke();
    ctx.restore();
    if (syncNow) syncDisplayFromStroke();
  };

  const paintQuadraticMidpoints = (
    steps: Array<{
      fromMid: { x: number; y: number };
      ctrl: { x: number; y: number };
      toMid: { x: number; y: number };
    }>
  ) => {
    if (steps.length === 0) return;
    const strokeCanvas = ensureStrokeCanvas();
    const ctx = strokeCanvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;
    ctx.save();
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.lineWidth = strokeWidth;
    ctx.strokeStyle = getActiveStrokeColor();
    ctx.beginPath();
    ctx.moveTo(steps[0].fromMid.x, steps[0].fromMid.y);
    for (const st of steps) {
      ctx.quadraticCurveTo(st.ctrl.x, st.ctrl.y, st.toMid.x, st.toMid.y);
    }
    ctx.stroke();
    ctx.restore();
    syncDisplayFromStroke();
  };

  const redrawPolylineFromBase = (points: Array<{ x: number; y: number }>) => {
    const base = dragBaseImageRef.current;
    if (!base || points.length === 0) return;
    const strokeCanvas = ensureStrokeCanvas();
    const ctx = strokeCanvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;
    ctx.putImageData(base, 0, 0);
    ctx.save();
    ctx.lineWidth = strokeWidth;
    ctx.strokeStyle = getActiveStrokeColor();
    ctx.lineJoin = 'round';
    if (lineStyle === 'dashed' && tool === 'draw') {
      ctx.lineCap = 'butt';
      ctx.setLineDash(getDashPattern());
    } else {
      ctx.lineCap = 'round';
      ctx.setLineDash([]);
    }
    ctx.beginPath();
    ctx.moveTo(points[0].x, points[0].y);
    if (points.length === 1) {
      ctx.lineTo(points[0].x + 0.01, points[0].y + 0.01);
    } else if (points.length === 2) {
      ctx.lineTo(points[1].x, points[1].y);
    } else {
      for (let i = 1; i < points.length - 1; i++) {
        const midX = (points[i].x + points[i + 1].x) * 0.5;
        const midY = (points[i].y + points[i + 1].y) * 0.5;
        ctx.quadraticCurveTo(points[i].x, points[i].y, midX, midY);
      }
      const last = points[points.length - 1];
      ctx.lineTo(last.x, last.y);
    }
    ctx.stroke();
    ctx.restore();
    syncDisplayFromStroke();
  };

  const updateHoverOverlay = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (e.pointerType === 'touch') {
      setHoverCssPos(null);
      return;
    }
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= 0) return;
    setHoverCssPos({
      x: e.clientX - rect.left,
      y: e.clientY - rect.top,
      displayWidth: rect.width,
    });
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    if (e.button === 1 || e.button === 3) {
      setStrokeWidth((w) => Math.max(3, w - 2));
      return;
    }
    if (e.button === 2 || e.button === 4) {
      setStrokeWidth((w) => Math.min(32, w + 2));
      return;
    }
    updateHoverOverlay(e);
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // ignore
    }
    const pt = getPointerPos(e);

    if (showDiagMenu) {
      const center = CANVAS_SIZE / 2;
      const dx = pt.x - center;
      const dy = pt.y - center;
      const dist = Math.hypot(dx, dy);
      const startPointerAngle = dist >= 12 ? (Math.atan2(dy, dx) * 180) / Math.PI : null;
      diagRotateRef.current = {
        startPointerAngle,
        startDiagAngle: diagAngleDeg,
        lastX: pt.x,
        lastY: pt.y,
        moved: false,
      };
      setIsRotatingDiag(true);
      setRulerMode('diag');
      return;
    }

    pushUndoSnapshot();
    isDrawingRef.current = true;
    lastPointRef.current = pt;
    lastMidPointRef.current = pt;

    const needsSnapshot = rulerMode !== 'free' || (lineStyle === 'dashed' && tool === 'draw');
    if (needsSnapshot) {
      const strokeCanvas = ensureStrokeCanvas();
      const ctx = strokeCanvas.getContext('2d', { willReadFrequently: true });
      dragBaseImageRef.current = ctx ? ctx.getImageData(0, 0, CANVAS_SIZE, CANVAS_SIZE) : null;
      dragAnchorRef.current = pt;
      freePointsRef.current = [pt];
      if (rulerMode !== 'free') {
        const axes =
          rulerMode === 'ortho' ? [0, 90] : getDiagAxesFromAngle(diagAngleDeg, diagDualAxis);
        activeGuideRef.current = { anchor: pt, angleDeg: axes[0] };
      } else {
        activeGuideRef.current = null;
      }
      redrawPolylineFromBase([pt]);
    } else {
      dragBaseImageRef.current = null;
      dragAnchorRef.current = null;
      freePointsRef.current = [];
      activeGuideRef.current = null;
      paintSegment(pt, pt);
    }
    schedulePreprocess();
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    updateHoverOverlay(e);
    const rot = diagRotateRef.current;
    if (rot) {
      const pt = getPointerPos(e);
      if (Math.hypot(pt.x - rot.lastX, pt.y - rot.lastY) >= 2) {
        rot.moved = true;
      }
      const center = CANVAS_SIZE / 2;
      const dx = pt.x - center;
      const dy = pt.y - center;
      const dist = Math.hypot(dx, dy);
      if (dist >= 12) {
        const curAngle = (Math.atan2(dy, dx) * 180) / Math.PI;
        if (rot.startPointerAngle === null) {
          rot.startPointerAngle = curAngle;
          rot.startDiagAngle = diagAngleDeg;
        } else {
          const delta = normalizeAngleDelta(curAngle - rot.startPointerAngle);
          setDiagAngleDeg(normalizeDiagAngle(rot.startDiagAngle + delta));
        }
      } else {
        const nudge = (pt.x - rot.lastX) * 0.6;
        if (Math.abs(nudge) >= 0.5) {
          setDiagAngleDeg((prev) => normalizeDiagAngle(prev + nudge));
        }
      }
      rot.lastX = pt.x;
      rot.lastY = pt.y;
      return;
    }

    if (!isDrawingRef.current || !lastPointRef.current) return;

    if (rulerMode !== 'free' && dragAnchorRef.current && dragBaseImageRef.current) {
      const pt = getPointerPos(e);
      const anchor = dragAnchorRef.current;
      const dist = Math.hypot(pt.x - anchor.x, pt.y - anchor.y);
      if (dist >= 3) {
        const { snapped, angleDeg } = snapPointByRuler(
          anchor,
          pt,
          rulerMode,
          diagAngleDeg,
          diagDualAxis
        );
        activeGuideRef.current = { anchor, angleDeg };
        redrawPolylineFromBase([anchor, snapped]);
        lastPointRef.current = snapped;
        lastMidPointRef.current = snapped;
      }
    } else if (lineStyle === 'dashed' && tool === 'draw' && dragBaseImageRef.current) {
      const coalescedPts = getCoalescedPointerPositions(e);
      const pts = freePointsRef.current;
      let appended = false;
      for (const pt of coalescedPts) {
        const last = pts[pts.length - 1];
        if (!last || Math.hypot(pt.x - last.x, pt.y - last.y) >= 1.8) {
          pts.push(pt);
          lastPointRef.current = pt;
          appended = true;
        }
      }
      if (appended) {
        redrawPolylineFromBase(pts);
      }
    } else {
      const coalescedPts = getCoalescedPointerPositions(e);
      const curveSteps: Array<{
        fromMid: { x: number; y: number };
        ctrl: { x: number; y: number };
        toMid: { x: number; y: number };
      }> = [];
      let prevPt = lastPointRef.current;
      let prevMid = lastMidPointRef.current ?? prevPt;
      for (const pt of coalescedPts) {
        if (Math.hypot(pt.x - prevPt.x, pt.y - prevPt.y) < 1.2) continue;
        const mid = {
          x: (prevPt.x + pt.x) * 0.5,
          y: (prevPt.y + pt.y) * 0.5,
        };
        curveSteps.push({ fromMid: prevMid, ctrl: prevPt, toMid: mid });
        prevPt = pt;
        prevMid = mid;
      }
      if (curveSteps.length > 0) {
        paintQuadraticMidpoints(curveSteps);
        lastPointRef.current = prevPt;
        lastMidPointRef.current = prevMid;
      }
    }
    schedulePreprocess();
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (diagRotateRef.current) {
      const didRotate = diagRotateRef.current.moved;
      diagRotateRef.current = null;
      setIsRotatingDiag(false);
      try {
        if (e.currentTarget.hasPointerCapture(e.pointerId)) {
          e.currentTarget.releasePointerCapture(e.pointerId);
        }
      } catch {
        // ignore
      }
      if (didRotate) {
        setRulerMode('diag');
        setShowDiagMenu(false);
      }
      return;
    }

    if (!isDrawingRef.current) return;
    if (
      rulerMode === 'free' &&
      !(lineStyle === 'dashed' && tool === 'draw') &&
      lastMidPointRef.current &&
      lastPointRef.current
    ) {
      const mid = lastMidPointRef.current;
      const end = lastPointRef.current;
      if (Math.hypot(end.x - mid.x, end.y - mid.y) >= 0.5) {
        paintSegment(mid, end, true);
      }
    }
    isDrawingRef.current = false;
    lastPointRef.current = null;
    lastMidPointRef.current = null;
    dragAnchorRef.current = null;
    dragBaseImageRef.current = null;
    freePointsRef.current = [];
    if (activeGuideRef.current) {
      activeGuideRef.current = null;
      syncDisplayFromStroke();
    }
    try {
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
    } catch {
      // ignore
    }
    if (rafPendingRef.current !== null) {
      window.cancelAnimationFrame(rafPendingRef.current);
      rafPendingRef.current = null;
    }
    updatePreprocess();
  };

  const handleInvert = () => {
    pushUndoSnapshot();
    const strokeCanvas = ensureStrokeCanvas();
    const ctx = strokeCanvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;
    const img = ctx.getImageData(0, 0, CANVAS_SIZE, CANVAS_SIZE);
    for (let i = 0; i < img.data.length; i += 4) {
      img.data[i] = 255 - img.data[i];
      img.data[i + 1] = 255 - img.data[i + 1];
      img.data[i + 2] = 255 - img.data[i + 2];
    }
    ctx.putImageData(img, 0, 0);
    syncDisplayFromStroke();
    updatePreprocess();
  };

  const doesCanvasMatchTemplate = (
    ctx: CanvasRenderingContext2D,
    tpl: ImageData
  ): boolean => {
    const cur = ctx.getImageData(0, 0, CANVAS_SIZE, CANVAS_SIZE);
    const a = cur.data;
    const b = tpl.data;
    for (let i = 0; i < a.length; i += 4) {
      if (
        Math.abs(a[i] - b[i]) > 2 ||
        Math.abs(a[i + 1] - b[i + 1]) > 2 ||
        Math.abs(a[i + 2] - b[i + 2]) > 2
      ) {
        return false;
      }
    }
    return true;
  };

  const handleClear = () => {
    const strokeCanvas = ensureStrokeCanvas();
    const ctx = strokeCanvas.getContext('2d', { willReadFrequently: true });
    const tpl = templateSnapshotRef.current;

    if (hasPinnedTemplate && tpl && ctx) {
      if (!doesCanvasMatchTemplate(ctx, tpl)) {
        // 1st click: remove drawn digit strokes while preserving the pinned background
        handleResetToTemplate();
        return;
      }
      // 2nd click (canvas already shows only pinned background): clear completely & unpin
      pushUndoSnapshot();
      ctx.fillStyle = '#000000';
      ctx.fillRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
      templateSnapshotRef.current = null;
      setHasPinnedTemplate(false);
      syncDisplayFromStroke();
      setSelectedClass(null);
      setSelectedHiddenIdx(null);
      updatePreprocess();
      return;
    }

    if (!prepResult.isEmpty || prepResult.belowMinStroke) {
      pushUndoSnapshot();
    }
    if (ctx) {
      ctx.fillStyle = '#000000';
      ctx.fillRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
    }
    syncDisplayFromStroke();
    setSelectedClass(null);
    setSelectedHiddenIdx(null);
    updatePreprocess();
  };

  const handlePinTemplate = () => {
    const strokeCanvas = ensureStrokeCanvas();
    const ctx = strokeCanvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;
    templateSnapshotRef.current = ctx.getImageData(0, 0, CANVAS_SIZE, CANVAS_SIZE);
    setHasPinnedTemplate(true);
  };

  const handleResetToTemplate = () => {
    const tpl = templateSnapshotRef.current;
    if (!tpl) return;
    pushUndoSnapshot();
    const strokeCanvas = ensureStrokeCanvas();
    const ctx = strokeCanvas.getContext('2d', { willReadFrequently: true });
    if (ctx) {
      ctx.putImageData(tpl, 0, 0);
    }
    syncDisplayFromStroke();
    setSelectedClass(null);
    setSelectedHiddenIdx(null);
    updatePreprocess();
  };

  const handleClearTemplate = () => {
    templateSnapshotRef.current = null;
    setHasPinnedTemplate(false);
  };

  const buildSavedJsonPayload = () =>
    JSON.stringify(
      {
        datasetName: 'repair_set_R_v3_64x64',
        exportedAt: new Date().toISOString(),
        inputShape: [64, 64],
        numClasses: CNN_NUM_CLASSES,
        oodClassIndex: CNN_OOD_CLASS,
        normalization: '[0, 1]',
        count: savedSamples.length,
        samples: savedSamples,
      },
      null,
      2
    );

  const sampleById = useMemo(
    () => new Map(savedSamples.map((s) => [s.id, s])),
    [savedSamples]
  );

  const sampleIdxById = useMemo(
    () => new Map(savedSamples.map((s, idx) => [s.id, idx])),
    [savedSamples]
  );

  const activeCollectSlot = useMemo(
    () => ALL_COLLECT_SLOTS.find((s) => s.id === activeCollectSlotId) ?? ALL_COLLECT_SLOTS[0],
    [activeCollectSlotId]
  );

  const activeCollectBlock = useMemo(
    () => COLLECT_BLOCKS.find((b) => b.id === activeCollectBlockId) ?? COLLECT_BLOCKS[0],
    [activeCollectBlockId]
  );

  const collectDoneCount = useMemo(
    () =>
      ALL_COLLECT_SLOTS.filter((s) => {
        const sid = collectSlotSamples[s.id];
        return Boolean(sid && sampleById.has(sid));
      }).length,
    [collectSlotSamples, sampleById]
  );

  const saveSampleWithLabel = (targetLabel: number): SavedSample | null => {
    if (!inference || prepResult.isEmpty) return null;
    const uid =
      typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
        ? crypto.randomUUID()
        : `${Date.now()}-${Math.random().toString(36).slice(2, 9)}`;
    const sample: SavedSample = {
      id: uid,
      createdAt: new Date().toISOString(),
      stateId: activeStateId,
      trueLabel: targetLabel,
      predictedLabel: inference.top1,
      probabilities: Array.from(inference.probabilities).map((p) => Number(p.toFixed(6))),
      input64x64: Array.from(prepResult.input64x64).map((v) => Number(v.toFixed(5))),
    };
    onSaveSample(sample);
    setConfirmingClearAll(false);
    setImportNotice(null);
    setSavedFlash(true);
    window.setTimeout(() => setSavedFlash(false), 1400);
    return sample;
  };

  const handleSave = () => {
    saveSampleWithLabel(trueLabel);
  };

  const handleSelectCollectSlot = (slot: CollectSlotDef) => {
    setActiveCollectSlotId(slot.id);
    setActiveCollectBlockId(slot.blockId);
    setTrueLabel(slot.label);
    setConfirmingResetPlan(false);
  };

  const handleSelectCollectBlock = (block: CollectBlockDef) => {
    setActiveCollectBlockId(block.id);
    const firstPending =
      block.slots.find((s) => {
        const sid = collectSlotSamples[s.id];
        return !(sid && sampleById.has(sid));
      }) ?? block.slots[0];
    if (firstPending) {
      setActiveCollectSlotId(firstPending.id);
      setTrueLabel(firstPending.label);
    }
    setConfirmingResetPlan(false);
  };

  const handleSaveCollectSlot = (resetCanvasAfter: boolean) => {
    const slot = activeCollectSlot;
    const saved = saveSampleWithLabel(slot.label);
    if (!saved) return;

    const nextMap = { ...collectSlotSamples, [slot.id]: saved.id };
    setCollectSlotSamples(nextMap);
    try {
      window.localStorage.setItem(COLLECT_PLAN_STORAGE_KEY, JSON.stringify(nextMap));
    } catch {
      // ignore storage errors
    }

    const curIdx = ALL_COLLECT_SLOTS.findIndex((s) => s.id === slot.id);
    let nextSlot: CollectSlotDef | null = null;
    for (let offset = 1; offset < ALL_COLLECT_SLOTS.length; offset++) {
      const cand = ALL_COLLECT_SLOTS[(curIdx + offset) % ALL_COLLECT_SLOTS.length];
      const sid = nextMap[cand.id];
      const done = Boolean(sid && sampleById.has(sid));
      if (!done) {
        nextSlot = cand;
        break;
      }
    }
    if (nextSlot) {
      setActiveCollectSlotId(nextSlot.id);
      setActiveCollectBlockId(nextSlot.blockId);
      setTrueLabel(nextSlot.label);
    }

    if (resetCanvasAfter) {
      if (hasPinnedTemplate) {
        handleResetToTemplate();
      } else {
        handleClear();
      }
    }
  };

  const handleResetCollectPlan = () => {
    setCollectSlotSamples({});
    try {
      window.localStorage.removeItem(COLLECT_PLAN_STORAGE_KEY);
    } catch {
      // ignore storage errors
    }
    setActiveCollectBlockId('b1');
    setActiveCollectSlotId(ALL_COLLECT_SLOTS[0].id);
    setTrueLabel(ALL_COLLECT_SLOTS[0].label);
    setConfirmingResetPlan(false);
  };

  const handleCopyJson = async () => {
    if (savedSamples.length === 0) return;
    const payload = buildSavedJsonPayload();
    try {
      await navigator.clipboard.writeText(payload);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      const ta = document.createElement('textarea');
      ta.value = payload;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      document.body.removeChild(ta);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    }
  };

  const handleDownloadJson = () => {
    if (savedSamples.length === 0) return;
    const payload = buildSavedJsonPayload();
    const blob = new Blob([payload], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const dateTag = new Date().toISOString().slice(0, 10);
    const a = document.createElement('a');
    a.href = url;
    a.download = `atdigit_R_${savedSamples.length}samples_${dateTag}.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  useEffect(() => {
    let active = true;
    fetch('/api/repair-set/status')
      .then((r) => (r.ok ? r.json() : null))
      .then(
        (
          data: {
            exists?: boolean;
            count?: number;
            mismatches?: number;
            savedAt?: string | null;
          } | null
        ) => {
          if (!active || !data || !data.exists) return;
          setServerSyncInfo({
            count: typeof data.count === 'number' ? data.count : 0,
            mismatches: typeof data.mismatches === 'number' ? data.mismatches : 0,
            savedAt: typeof data.savedAt === 'string' ? data.savedAt : null,
          });
        }
      )
      .catch(() => {
        // ignore offline check
      });
    return () => {
      active = false;
    };
  }, []);

  const handleUploadRepairSet = async () => {
    if (savedSamples.length === 0 || uploadingRepairSet) return;
    setUploadingRepairSet(true);
    setServerSyncError(null);
    try {
      const resp = await fetch('/api/repair-set', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          exportedAt: new Date().toISOString(),
          collectSlotSamples,
          samples: savedSamples,
        }),
      });
      const raw = await resp.text();
      if (raw.trimStart().startsWith('<')) {
        throw new Error(t.inspect.sentToProjectErr);
      }
      const data = JSON.parse(raw) as {
        error?: string;
        count?: number;
        mismatches?: number;
        savedAt?: string;
      };
      if (!resp.ok) {
        throw new Error(typeof data.error === 'string' ? data.error : t.inspect.sentToProjectErr);
      }
      setServerSyncInfo({
        count: typeof data.count === 'number' ? data.count : savedSamples.length,
        mismatches: typeof data.mismatches === 'number' ? data.mismatches : 0,
        savedAt: typeof data.savedAt === 'string' ? data.savedAt : new Date().toISOString(),
      });
    } catch (err) {
      setServerSyncError(
        err instanceof Error ? err.message : t.inspect.sentToProjectErr
      );
    } finally {
      setUploadingRepairSet(false);
    }
  };

  const handleImportFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    setImportError(null);
    setImportNotice(null);
    try {
      const text = await file.text();
      const parsed = JSON.parse(text);
      const rawList = Array.isArray(parsed) ? parsed : parsed?.samples;
      if (!Array.isArray(rawList)) {
        throw new Error('Missing samples array');
      }
      const valid: SavedSample[] = [];
      for (let i = 0; i < rawList.length; i++) {
        const item = rawList[i];
        if (!item || !Array.isArray(item.input64x64) || item.input64x64.length !== 4096) {
          continue;
        }
        const tLabel =
          typeof item.trueLabel === 'number' &&
          item.trueLabel >= 0 &&
          item.trueLabel < CNN_NUM_CLASSES
            ? item.trueLabel
            : CNN_OOD_CLASS;
        const pLabel =
          typeof item.predictedLabel === 'number' &&
          item.predictedLabel >= 0 &&
          item.predictedLabel < CNN_NUM_CLASSES
            ? item.predictedLabel
            : tLabel;
        const probs =
          Array.isArray(item.probabilities) && item.probabilities.length === CNN_NUM_CLASSES
            ? item.probabilities.map((p: unknown) => (typeof p === 'number' ? p : 0))
            : new Array(CNN_NUM_CLASSES).fill(0);
        valid.push({
          id:
            typeof item.id === 'string' && item.id.length > 0
              ? item.id
              : `imp-${Date.now()}-${i}-${Math.random().toString(36).slice(2, 6)}`,
          createdAt: typeof item.createdAt === 'string' ? item.createdAt : new Date().toISOString(),
          stateId: typeof item.stateId === 'string' ? item.stateId : activeStateId,
          trueLabel: tLabel,
          predictedLabel: pLabel,
          probabilities: probs,
          input64x64: item.input64x64.map((v: unknown) => (typeof v === 'number' ? v : 0)),
        });
      }
      if (valid.length === 0) {
        throw new Error('No valid 64x64 samples found');
      }
      const existingIds = new Set(savedSamples.map((s) => s.id));
      const newCount = valid.filter((s) => !existingIds.has(s.id)).length;
      onImportSamples(valid);
      setImportNotice(
        newCount > 0
          ? `${t.inspect.importSummaryPrefix}: ${nf(valid.length, locale)} (+${nf(newCount, locale)} ${t.inspect.importAddedLabel})`
          : `${t.inspect.importSummaryPrefix}: ${nf(valid.length, locale)} (${t.inspect.importAlreadyPresentLabel})`
      );
      window.setTimeout(() => setImportNotice(null), 4000);
    } catch {
      setImportError(t.inspect.importError);
    }
  };

  const formatClassLabel = (k: number) =>
    k === CNN_OOD_CLASS ? t.inspect.oodLabel : nf(k, locale);

  return (
    <div className="space-y-6">
      {/* Golden-Ratio Workspace Split: Canvas + 64x64 Input | 11-Class Prediction */}
      <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,1.618fr)_minmax(0,1fr)] border-2 border-zinc-900 dark:border-zinc-500 bg-white dark:bg-[#17191e]">
        {/* Left (61.8%): Drawing Canvas & 64x64 Preprocessed Input */}
        <div className="p-5 sm:p-6 border-b-2 lg:border-b-0 lg:border-r-2 border-zinc-900 dark:border-zinc-500 space-y-4">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h2 className="text-base font-semibold tracking-tight">{t.inspect.canvasTitle}</h2>
            <span className="text-xs text-zinc-500 dark:text-zinc-400">{t.inspect.canvasHint}</span>
          </div>

          <div className="flex flex-col sm:flex-row items-start gap-6">
            {/* Drawing Surface */}
            <div className="space-y-3 shrink-0">
              <div className="relative w-[280px] sm:w-[340px] lg:w-[340px] xl:w-[380px] aspect-square border-2 border-zinc-900 dark:border-zinc-400 bg-black overflow-hidden">
                <canvas
                  ref={displayCanvasRef}
                  onPointerEnter={updateHoverOverlay}
                  onPointerDown={handlePointerDown}
                  onPointerMove={handlePointerMove}
                  onPointerUp={handlePointerUp}
                  onPointerCancel={handlePointerUp}
                  onPointerLeave={() => setHoverCssPos(null)}
                  onLostPointerCapture={handlePointerUp}
                  onContextMenu={(e) => e.preventDefault()}
                  onAuxClick={(e) => e.preventDefault()}
                  className={`w-full h-full touch-none block ${
                    showDiagMenu
                      ? isRotatingDiag
                        ? 'cursor-grabbing'
                        : 'cursor-grab'
                      : cursorMode === 'circle'
                      ? 'cursor-none'
                      : 'cursor-crosshair'
                  }`}
                />
                {(showDiagMenu || rulerMode === 'diag') && (
                  <div
                    aria-hidden="true"
                    className={`pointer-events-none absolute top-2 left-2 px-2 py-0.5 text-[11px] font-mono-tabular border ${
                      showDiagMenu
                        ? 'bg-zinc-900/90 text-[#3dff8f] border-[#3dff8f]/70 font-semibold'
                        : 'bg-black/75 text-zinc-100 border-zinc-500'
                    }`}
                  >
                    {diagAngleDeg > 0 ? `+${diagAngleDeg}` : diagAngleDeg}°
                    {diagDualAxis ? ' ±' : ''}
                    {showDiagMenu ? ` · ${t.inspect.diagDragCanvasHint}` : ''}
                  </div>
                )}
                {!showDiagMenu && cursorMode === 'circle' && hoverCssPos && (
                  <div
                    aria-hidden="true"
                    className="pointer-events-none absolute rounded-full flex items-center justify-center"
                    style={{
                      left: `${hoverCssPos.x}px`,
                      top: `${hoverCssPos.y}px`,
                      width: `${Math.max(4, (strokeWidth / CANVAS_SIZE) * hoverCssPos.displayWidth)}px`,
                      height: `${Math.max(4, (strokeWidth / CANVAS_SIZE) * hoverCssPos.displayWidth)}px`,
                      transform: 'translate(-50%, -50%)',
                      border:
                        tool === 'erase'
                          ? '1.5px dashed #F0402A'
                          : '1.5px solid rgba(255, 255, 255, 0.92)',
                      boxShadow: '0 0 0 1px rgba(0, 0, 0, 0.65)',
                    }}
                  >
                    <span
                      className="block rounded-full"
                      style={{
                        width: '2px',
                        height: '2px',
                        backgroundColor: tool === 'erase' ? '#F0402A' : 'rgba(255, 255, 255, 0.9)',
                      }}
                    />
                  </div>
                )}
              </div>

              {/* Single-Row Controls (Left-Handed Reversed Order): Clear | Redo | Undo | Invert | Eraser | Pencil */}
              <div className="flex flex-nowrap items-center justify-between gap-1 w-[280px] sm:w-[340px] lg:w-[340px] xl:w-[380px]">
                <button
                  type="button"
                  onClick={handleClear}
                  aria-label={t.inspect.clear}
                  title={t.inspect.clear}
                  className="flex items-center justify-center gap-1 px-2 py-2 text-xs font-medium border border-zinc-300 dark:border-zinc-600 text-zinc-700 dark:text-zinc-200 hover:border-[#F0402A] hover:text-[#F0402A] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <RotateCcw className="w-3.5 h-3.5 shrink-0" />
                  <span className="hidden xl:inline">{t.inspect.clear}</span>
                </button>
                <button
                  type="button"
                  disabled={redoDepth === 0}
                  onClick={handleRedo}
                  title={`${t.inspect.redo} (Ctrl+Y)`}
                  aria-label={t.inspect.redo}
                  className="flex items-center justify-center gap-1 px-2 py-2 text-xs font-medium border border-zinc-300 dark:border-zinc-600 text-zinc-700 dark:text-zinc-200 hover:border-zinc-900 dark:hover:border-zinc-300 disabled:opacity-40 disabled:cursor-not-allowed transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <Redo2 className="w-3.5 h-3.5 shrink-0" />
                  {redoDepth > 0 && (
                    <span className="font-mono-tabular text-[11px]">{redoDepth}</span>
                  )}
                </button>
                <button
                  type="button"
                  disabled={undoDepth === 0}
                  onClick={handleUndo}
                  title={`${t.inspect.undo} (Ctrl+Z)`}
                  aria-label={t.inspect.undo}
                  className="flex items-center justify-center gap-1 px-2 py-2 text-xs font-medium border border-zinc-300 dark:border-zinc-600 text-zinc-700 dark:text-zinc-200 hover:border-zinc-900 dark:hover:border-zinc-300 disabled:opacity-40 disabled:cursor-not-allowed transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <Undo2 className="w-3.5 h-3.5 shrink-0" />
                  {undoDepth > 0 && (
                    <span className="font-mono-tabular text-[11px]">{undoDepth}</span>
                  )}
                </button>
                <button
                  type="button"
                  onClick={handleInvert}
                  title={t.inspect.invert}
                  aria-label={t.inspect.invert}
                  className="flex items-center justify-center gap-1 px-2 py-2 text-xs font-medium border border-zinc-300 dark:border-zinc-600 text-zinc-700 dark:text-zinc-200 hover:border-zinc-900 dark:hover:border-zinc-300 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <Contrast className="w-3.5 h-3.5 shrink-0" />
                  <span className="hidden xl:inline">{t.inspect.invert}</span>
                </button>
                <button
                  type="button"
                  onClick={() => setTool('erase')}
                  title={t.inspect.eraser}
                  aria-label={t.inspect.eraser}
                  className={`flex items-center justify-center gap-1 px-2 py-2 text-xs font-medium border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    tool === 'erase'
                      ? 'bg-zinc-900 text-white border-zinc-900 dark:bg-zinc-100 dark:text-zinc-950 dark:border-zinc-100'
                      : 'bg-transparent text-zinc-700 dark:text-zinc-200 border-zinc-300 dark:border-zinc-600 hover:border-zinc-900 dark:hover:border-zinc-300'
                  }`}
                >
                  <Eraser className="w-3.5 h-3.5 shrink-0" />
                  <span className="hidden sm:inline">{t.inspect.eraser}</span>
                </button>
                <button
                  type="button"
                  onClick={() => setTool('draw')}
                  title={t.inspect.draw}
                  aria-label={t.inspect.draw}
                  className={`flex items-center justify-center gap-1 px-2 py-2 text-xs font-medium border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    tool === 'draw'
                      ? 'bg-zinc-900 text-white border-zinc-900 dark:bg-zinc-100 dark:text-zinc-950 dark:border-zinc-100'
                      : 'bg-transparent text-zinc-700 dark:text-zinc-200 border-zinc-300 dark:border-zinc-600 hover:border-zinc-900 dark:hover:border-zinc-300'
                  }`}
                >
                  <Pen className="w-3.5 h-3.5 shrink-0" />
                  <span className="hidden sm:inline">{t.inspect.draw}</span>
                </button>
              </div>

              {/* Compact Drafting Controls: Ruler (Free / Ortho / Diag + Gear) & Dashed Stroke */}
              <div className="relative flex flex-wrap items-center justify-between gap-1.5 w-[280px] sm:w-[340px] lg:w-[340px] xl:w-[380px]">
                <div className="flex items-center border border-zinc-300 dark:border-zinc-600">
                  <button
                    type="button"
                    onClick={() => {
                      setRulerMode('free');
                      setShowDiagMenu(false);
                    }}
                    className={`px-2 py-1 text-[11px] font-medium border-r border-zinc-300 dark:border-zinc-600 cursor-pointer whitespace-nowrap transition-colors ${
                      rulerMode === 'free'
                        ? 'bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-950'
                        : 'text-zinc-700 dark:text-zinc-200 hover:bg-zinc-100 dark:hover:bg-zinc-800'
                    }`}
                  >
                    {t.inspect.rulerFree}
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setRulerMode('ortho');
                      setShowDiagMenu(false);
                    }}
                    className={`px-2 py-1 text-[11px] font-medium border-r border-zinc-300 dark:border-zinc-600 cursor-pointer whitespace-nowrap transition-colors ${
                      rulerMode === 'ortho'
                        ? 'bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-950'
                        : 'text-zinc-700 dark:text-zinc-200 hover:bg-zinc-100 dark:hover:bg-zinc-800'
                    }`}
                  >
                    {t.inspect.rulerOrtho}
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setRulerMode('diag');
                      setShowDiagMenu(false);
                    }}
                    className={`px-2 py-1 text-[11px] font-medium border-r border-zinc-300 dark:border-zinc-600 cursor-pointer whitespace-nowrap transition-colors ${
                      rulerMode === 'diag'
                        ? 'bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-950'
                        : 'text-zinc-700 dark:text-zinc-200 hover:bg-zinc-100 dark:hover:bg-zinc-800'
                    }`}
                  >
                    {t.inspect.rulerDiag}
                    {rulerMode === 'diag' && (
                      <span className="ml-1 font-mono-tabular opacity-80">
                        {diagAngleDeg > 0 ? `+${diagAngleDeg}` : diagAngleDeg}°
                      </span>
                    )}
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      setShowDiagMenu((prev) => {
                        const next = !prev;
                        if (next) setRulerMode('diag');
                        return next;
                      })
                    }
                    title={t.inspect.diagAngleTitle}
                    aria-label={t.inspect.diagAngleTitle}
                    className={`px-1.5 py-1 text-[11px] cursor-pointer transition-colors ${
                      showDiagMenu
                        ? 'bg-[#F0402A] text-white'
                        : rulerMode === 'diag'
                        ? 'text-[#F0402A] hover:bg-zinc-100 dark:hover:bg-zinc-800'
                        : 'text-zinc-500 dark:text-zinc-400 hover:bg-zinc-100 dark:hover:bg-zinc-800'
                    }`}
                  >
                    <Settings className="w-3.5 h-3.5" />
                  </button>
                </div>

                <div className="flex items-center border border-zinc-300 dark:border-zinc-600">
                  <button
                    type="button"
                    onClick={() => setLineStyle('solid')}
                    className={`px-2 py-1 text-[11px] font-medium border-r border-zinc-300 dark:border-zinc-600 cursor-pointer whitespace-nowrap transition-colors ${
                      lineStyle === 'solid'
                        ? 'bg-zinc-600 text-white dark:bg-zinc-400 dark:text-zinc-950'
                        : 'text-zinc-700 dark:text-zinc-200 hover:bg-zinc-100 dark:hover:bg-zinc-800'
                    }`}
                  >
                    {t.inspect.lineStyleSolid}
                  </button>
                  <button
                    type="button"
                    onClick={() => setLineStyle('dashed')}
                    className={`px-2 py-1 text-[11px] font-medium cursor-pointer whitespace-nowrap transition-colors ${
                      lineStyle === 'dashed'
                        ? 'bg-zinc-600 text-white dark:bg-zinc-400 dark:text-zinc-950'
                        : 'text-zinc-700 dark:text-zinc-200 hover:bg-zinc-100 dark:hover:bg-zinc-800'
                    }`}
                  >
                    {t.inspect.lineStyleDashed}
                  </button>
                </div>

                {lineStyle === 'dashed' && (
                  <div className="w-full flex items-center justify-between gap-2 pt-0.5 text-[11px]">
                    <span className="text-zinc-500 dark:text-zinc-400">
                      {t.inspect.dashDensityLabel}:
                    </span>
                    <div className="flex items-center border border-zinc-300 dark:border-zinc-600">
                      {([1, 2, 3, 4] as DashDensity[]).map((step) => (
                        <button
                          key={step}
                          type="button"
                          onClick={() => setDashDensity(step)}
                          className={`px-2 py-0.5 font-mono-tabular border-r last:border-r-0 border-zinc-300 dark:border-zinc-600 cursor-pointer transition-colors ${
                            dashDensity === step
                              ? 'bg-zinc-600 text-white dark:bg-zinc-400 dark:text-zinc-950'
                              : 'text-zinc-700 dark:text-zinc-200 hover:bg-zinc-100 dark:hover:bg-zinc-800'
                          }`}
                        >
                          {step}×
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {showDiagMenu && (
                  <div className="w-full p-2.5 border-2 border-[#F0402A] bg-zinc-50 dark:bg-[#13151a] space-y-2 text-[11px]">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-semibold text-zinc-900 dark:text-zinc-100 font-mono-tabular">
                        {t.inspect.diagAngleTitle}:{' '}
                        <span className="text-[#F0402A]">
                          {diagAngleDeg > 0 ? `+${diagAngleDeg}` : diagAngleDeg}°
                        </span>
                      </span>
                      <div className="flex items-center gap-1">
                        <button
                          type="button"
                          onClick={() => setDiagDualAxis((prev) => !prev)}
                          className={`px-2 py-0.5 border font-medium cursor-pointer transition-colors ${
                            diagDualAxis
                              ? 'bg-zinc-900 text-white border-zinc-900 dark:bg-zinc-100 dark:text-zinc-950 dark:border-zinc-100'
                              : 'border-zinc-300 dark:border-zinc-600 text-zinc-700 dark:text-zinc-200 hover:border-zinc-900'
                          }`}
                        >
                          {t.inspect.diagDualAxisLabel}
                        </button>
                        <button
                          type="button"
                          onClick={() => {
                            setRulerMode('diag');
                            setShowDiagMenu(false);
                          }}
                          className="px-2 py-0.5 font-semibold bg-[#F0402A] text-white hover:bg-[#d93521] cursor-pointer"
                        >
                          {t.inspect.diagDoneBtn}
                        </button>
                      </div>
                    </div>

                    <input
                      type="range"
                      min={-89}
                      max={90}
                      step={1}
                      value={diagAngleDeg}
                      onChange={(e) => {
                        setDiagAngleDeg(Number(e.target.value));
                        setRulerMode('diag');
                      }}
                      className="w-full accent-[#F0402A] cursor-pointer"
                    />

                    <div className="flex flex-wrap items-center gap-1">
                      {(
                        [
                          { deg: -45, label: '−45° ╱' },
                          { deg: 45, label: '+45° ╲' },
                          { deg: -63, label: `−63° ╱ (${t.inspect.diagPostalLabel})` },
                          { deg: 63, label: `+63° ╲ (${t.inspect.diagPostalLabel})` },
                          { deg: -30, label: '−30° ╱' },
                          { deg: 30, label: '+30° ╲' },
                        ] as Array<{ deg: number; label: string }>
                      ).map((preset) => (
                        <button
                          key={preset.label}
                          type="button"
                          onClick={() => {
                            setDiagAngleDeg(preset.deg);
                            setRulerMode('diag');
                            setShowDiagMenu(false);
                          }}
                          className={`px-2 py-0.5 border font-mono-tabular cursor-pointer transition-colors ${
                            diagAngleDeg === preset.deg
                              ? 'bg-[#F0402A] text-white border-[#F0402A]'
                              : 'border-zinc-300 dark:border-zinc-600 text-zinc-700 dark:text-zinc-200 hover:border-zinc-900 dark:hover:border-zinc-300'
                          }`}
                        >
                          {preset.label}
                        </button>
                      ))}
                    </div>

                    <div className="text-[10px] text-zinc-600 dark:text-zinc-300 font-medium">
                      {t.inspect.diagDragCanvasHint}
                    </div>
                  </div>
                )}
              </div>

              {/* Ink Brightness Row (100% / 55% / 25%) */}
              <div className="flex items-center justify-between gap-2 w-[280px] sm:w-[340px] lg:w-[340px] xl:w-[380px]">
                <span className="text-[11px] text-zinc-500 dark:text-zinc-400">
                  {t.inspect.inkBrightnessLabel}:
                </span>
                <div className="flex items-center border border-zinc-300 dark:border-zinc-600">
                  {([1, 0.55, 0.25] as InkBrightness[]).map((val) => (
                    <button
                      key={val}
                      type="button"
                      onClick={() => {
                        setInkBrightness(val);
                        setTool('draw');
                      }}
                      className={`px-2 py-1 text-[11px] font-mono-tabular border-r last:border-r-0 border-zinc-300 dark:border-zinc-600 cursor-pointer transition-colors ${
                        inkBrightness === val && tool === 'draw'
                          ? 'bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-950'
                          : 'text-zinc-700 dark:text-zinc-200 hover:bg-zinc-100 dark:hover:bg-zinc-800'
                      }`}
                    >
                      {Math.round(val * 100)}%
                    </button>
                  ))}
                </div>
              </div>

              {/* Dedicated Anchored Row for Pin Background (never jumps horizontally or vertically) */}
              <div className="flex items-center justify-start gap-1.5 w-[280px] sm:w-[340px] lg:w-[340px] xl:w-[380px]">
                <button
                  type="button"
                  onClick={handlePinTemplate}
                  title={t.inspect.pinTemplate}
                  className={`flex items-center gap-1 px-2 py-1 text-[11px] font-medium border cursor-pointer whitespace-nowrap transition-colors ${
                    hasPinnedTemplate
                      ? 'border-zinc-900 dark:border-zinc-200 text-zinc-900 dark:text-zinc-100'
                      : 'border-zinc-300 dark:border-zinc-600 text-zinc-700 dark:text-zinc-200 hover:border-zinc-900 dark:hover:border-zinc-300'
                  }`}
                >
                  <Pin className="w-3 h-3 shrink-0" />
                  <span>{t.inspect.pinTemplate}</span>
                </button>
                {hasPinnedTemplate && (
                  <>
                    <button
                      type="button"
                      onClick={handleResetToTemplate}
                      className="px-2 py-1 text-[11px] font-semibold bg-[#F0402A] text-white hover:bg-[#d93521] cursor-pointer whitespace-nowrap transition-colors"
                    >
                      {t.inspect.resetToTemplate}
                    </button>
                    <button
                      type="button"
                      onClick={handleClearTemplate}
                      title={t.inspect.clearTemplate}
                      aria-label={t.inspect.clearTemplate}
                      className="p-1 text-[11px] border border-zinc-300 dark:border-zinc-600 text-zinc-500 hover:border-[#F0402A] hover:text-[#F0402A] cursor-pointer transition-colors"
                    >
                      <PinOff className="w-3 h-3" />
                    </button>
                  </>
                )}
              </div>

              {/* Stroke Width Slider + Photoshop-style Brush Circle / Crosshair Cursor Toggle */}
              <div className="pt-0.5 w-[280px] sm:w-[340px] lg:w-[340px] xl:w-[380px]">
                <div className="flex items-center justify-between gap-2 text-xs mb-1">
                  <label htmlFor="stroke-slider" className="text-zinc-600 dark:text-zinc-300">
                    {t.inspect.strokeWidth}
                  </label>
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() =>
                        setCursorMode((prev) => (prev === 'circle' ? 'crosshair' : 'circle'))
                      }
                      title={t.inspect.cursorToggleTitle}
                      className="px-2 py-0.5 text-[11px] font-medium border border-zinc-300 dark:border-zinc-600 text-zinc-700 dark:text-zinc-200 hover:border-zinc-900 dark:hover:border-zinc-200 cursor-pointer whitespace-nowrap transition-colors"
                    >
                      {cursorMode === 'circle' ? t.inspect.cursorBrush : t.inspect.cursorCross}
                    </button>
                    <div className="flex items-center border border-zinc-300 dark:border-zinc-600">
                      <button
                        type="button"
                        onClick={() => setStrokeWidth((w) => Math.max(3, w - 2))}
                        title="−2 px ([)"
                        className="px-1.5 py-0.5 text-[11px] font-mono font-semibold border-r border-zinc-300 dark:border-zinc-600 hover:bg-zinc-100 dark:hover:bg-zinc-800 cursor-pointer"
                      >
                        −
                      </button>
                      <span className="px-1.5 font-mono-tabular font-medium">
                        {nf(strokeWidth, locale)} {t.inspect.pxUnit}
                      </span>
                      <button
                        type="button"
                        onClick={() => setStrokeWidth((w) => Math.min(32, w + 2))}
                        title="+2 px (])"
                        className="px-1.5 py-0.5 text-[11px] font-mono font-semibold border-l border-zinc-300 dark:border-zinc-600 hover:bg-zinc-100 dark:hover:bg-zinc-800 cursor-pointer"
                      >
                        +
                      </button>
                    </div>
                  </div>
                </div>
                <input
                  id="stroke-slider"
                  type="range"
                  min={3}
                  max={32}
                  step={1}
                  value={strokeWidth}
                  onChange={(e) => setStrokeWidth(Number(e.target.value))}
                  className="w-full accent-[#F0402A] cursor-pointer"
                />
                <p className="mt-2 text-[11px] leading-snug text-zinc-500 dark:text-zinc-400">
                  {t.inspect.scopeRule}
                </p>
              </div>
            </div>

            {/* 64x64 Exact Preprocessed Input */}
            <div className="flex-1 min-w-0 space-y-3">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-semibold tracking-tight text-zinc-800 dark:text-zinc-200">
                  {t.inspect.networkInputTitle}
                </span>
                {prepResult.polarityInverted && (
                  <span className="text-[11px] font-mono text-[#F0402A]">
                    {t.inspect.polarityInvertedNote}
                  </span>
                )}
              </div>

              <div className="relative inline-block border-2 border-zinc-900 dark:border-zinc-400 bg-black">
                <canvas
                  ref={preview64Ref}
                  width={64}
                  height={64}
                  className="w-[176px] h-[176px] lg:w-[192px] lg:h-[192px] xl:w-[224px] xl:h-[224px] block"
                  style={{ imageRendering: 'pixelated' }}
                />
                {prepResult.isEmpty && (
                  <div className="absolute inset-0 flex items-center justify-center bg-black/75 text-[11px] text-zinc-300 font-mono text-center px-3">
                    {prepResult.belowMinStroke
                      ? t.inspect.minStrokeWarning
                      : t.inspect.networkInputEmpty}
                  </div>
                )}
              </div>

              <dl className="grid grid-cols-1 gap-2 pt-2 text-xs border-t border-zinc-200 dark:border-zinc-700">
                <div className="flex items-center justify-between gap-2">
                  <dt className="text-zinc-500 dark:text-zinc-400">{t.inspect.bboxLabel}</dt>
                  <dd className="font-mono-tabular">
                    {prepResult.targetSize
                      ? `${nf(prepResult.targetSize.width, locale)}×${nf(prepResult.targetSize.height, locale)} → 44×44`
                      : '—'}
                  </dd>
                </div>
                <div className="flex items-center justify-between gap-2">
                  <dt className="text-zinc-500 dark:text-zinc-400">{t.inspect.comLabel}</dt>
                  <dd className="font-mono-tabular">
                    {prepResult.centerOfMass
                      ? `(${nf(prepResult.centerOfMass.x, locale, { minimumFractionDigits: 1, maximumFractionDigits: 1 })}, ${nf(prepResult.centerOfMass.y, locale, { minimumFractionDigits: 1, maximumFractionDigits: 1 })})`
                      : '—'}
                  </dd>
                </div>
                <div className="flex items-center justify-between gap-2">
                  <dt className="text-zinc-500 dark:text-zinc-400">{t.inspect.activePxLabel}</dt>
                  <dd className="font-mono-tabular">{nf(prepResult.activePixels, locale)}</dd>
                </div>
              </dl>
            </div>
          </div>
        </div>

        {/* Right (38.2%): Top-1 CNN Answer + Tabbed Distribution / Quick Data Collector */}
        <div className="p-5 sm:p-6 space-y-4 bg-zinc-50/70 dark:bg-[#1a1d24]">
          <div className="space-y-1">
            <h2 className="text-base font-semibold tracking-tight">{t.inspect.resultTitle}</h2>
            <p className="text-xs text-zinc-500 dark:text-zinc-400">
              {t.inspect.singleAttemptNote}
            </p>
          </div>

          {/* Always-visible Top-1 Metric Banner */}
          <div className="grid grid-cols-3 border border-zinc-300 dark:border-zinc-600 bg-white dark:bg-[#13151a]">
            <div className="p-3.5 border-r border-zinc-300 dark:border-zinc-600">
              <div className="text-xs text-zinc-500 dark:text-zinc-400 mb-1">
                {t.inspect.top1Label}
              </div>
              <div
                className={`font-bold font-mono-tabular leading-tight ${
                  inference
                    ? inference.isOod
                      ? 'text-lg sm:text-xl text-[#F0402A]'
                      : 'text-4xl leading-none text-[#F0402A]'
                    : 'text-2xl text-zinc-400 dark:text-zinc-500'
                }`}
              >
                {inference ? formatClassLabel(inference.top1) : '—'}
              </div>
            </div>
            <div className="p-3.5 border-r border-zinc-300 dark:border-zinc-600">
              <div className="text-xs text-zinc-500 dark:text-zinc-400 mb-1">
                {t.inspect.confidenceLabel}
              </div>
              <div className="text-xl sm:text-2xl font-semibold font-mono-tabular leading-tight">
                {inference
                  ? `${nf(inference.confidence * 100, locale, {
                      minimumFractionDigits: 1,
                      maximumFractionDigits: 1,
                    })}%`
                  : '—'}
              </div>
            </div>
            <div className="p-3.5">
              <div className="text-xs text-zinc-500 dark:text-zinc-400 mb-1">
                {t.inspect.logitLabel}
              </div>
              <div className="text-xl sm:text-2xl font-semibold font-mono-tabular leading-tight">
                {inference
                  ? nf(inference.logits[inference.top1], locale, {
                      minimumFractionDigits: 2,
                      maximumFractionDigits: 2,
                    })
                  : '—'}
              </div>
            </div>
          </div>

          {/* Right Panel Sub-Tabs ("корешки"): Probabilities vs Quick Collect (Inverted Black/White Highlight) */}
          <div className="grid grid-cols-2 border-2 border-zinc-900 dark:border-zinc-300 bg-zinc-100 dark:bg-[#1a1d24] text-xs">
            <button
              type="button"
              onClick={() => setRightPanelTab('probs')}
              className={`px-3 py-2 font-semibold border-r border-zinc-900 dark:border-zinc-300 cursor-pointer transition-colors truncate ${
                rightPanelTab === 'probs'
                  ? 'bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-950'
                  : 'text-zinc-600 dark:text-zinc-400 hover:bg-zinc-200/70 dark:hover:bg-zinc-800/70'
              }`}
            >
              {t.inspect.rightTabProbs}
            </button>
            <button
              type="button"
              onClick={() => {
                setRightPanelTab('collect');
                setTrueLabel(activeCollectSlot.label);
              }}
              className={`px-3 py-2 font-semibold cursor-pointer transition-colors flex items-center justify-center gap-1.5 truncate ${
                rightPanelTab === 'collect'
                  ? 'bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-950'
                  : 'text-zinc-600 dark:text-zinc-400 hover:bg-zinc-200/70 dark:hover:bg-zinc-800/70'
              }`}
            >
              <Plus className="w-3.5 h-3.5 shrink-0" />
              <span className="truncate">{t.inspect.rightTabCollect}</span>
              <span
                className={`px-1.5 py-0.5 text-[10px] font-mono-tabular ${
                  rightPanelTab === 'collect'
                    ? 'bg-white/20 text-white dark:bg-black/15 dark:text-zinc-950'
                    : 'bg-zinc-200 dark:bg-zinc-700 text-zinc-700 dark:text-zinc-200'
                }`}
              >
                {nf(collectDoneCount, locale)}/{nf(ALL_COLLECT_SLOTS.length, locale)}
              </span>
            </button>
          </div>

          {rightPanelTab === 'probs' ? (
            !inference ? (
              <div className="h-[220px] flex items-center justify-center border border-dashed border-zinc-300 dark:border-zinc-600 text-sm text-zinc-500 dark:text-zinc-400 px-6 text-center">
                {prepResult.belowMinStroke ? t.inspect.minStrokeWarning : t.inspect.drawPrompt}
              </div>
            ) : (
              /* 11-Class Probability Bars (0..9 + Class 10 OOD) */
              <div className="space-y-1.5">
                <div className="flex items-baseline justify-between gap-2 pb-1">
                  <span className="text-xs font-semibold">{t.inspect.probsTitle}</span>
                  <span className="text-[11px] text-zinc-500 dark:text-zinc-400">
                    {t.inspect.probsHint}
                  </span>
                </div>
                <div className="space-y-1">
                  {Array.from({ length: CNN_NUM_CLASSES }, (_, k) => {
                    const prob = inference.probabilities[k];
                    const isTop1 = k === inference.top1;
                    const isExplained = k === explainedClass;
                    const isOodRow = k === CNN_OOD_CLASS;
                    return (
                      <button
                        key={k}
                        type="button"
                        onClick={() => setSelectedClass(k)}
                        className={`w-full grid grid-cols-[68px_1fr_54px] items-center gap-2 px-2 py-1 text-left transition-colors cursor-pointer border ${
                          isExplained
                            ? 'border-zinc-900 dark:border-zinc-200 bg-white dark:bg-[#13151a]'
                            : 'border-transparent hover:bg-zinc-100 dark:hover:bg-zinc-800/60'
                        } ${isOodRow ? 'border-t-zinc-300 dark:border-t-zinc-600 mt-1 pt-1.5' : ''}`}
                      >
                        <span
                          className={`font-mono-tabular text-xs font-semibold truncate ${
                            isTop1 ? 'text-[#F0402A]' : 'text-zinc-700 dark:text-zinc-300'
                          }`}
                        >
                          {isOodRow ? t.inspect.oodLabel : nf(k, locale)}
                        </span>
                        <div className="h-3.5 bg-zinc-200 dark:bg-zinc-700 relative overflow-hidden">
                          <div
                            className={`h-full ${
                              isTop1 ? 'bg-[#F0402A]' : 'bg-zinc-900 dark:bg-zinc-200'
                            }`}
                            style={{ width: `${Math.max(0.5, prob * 100)}%` }}
                          />
                        </div>
                        <span className="font-mono-tabular text-xs text-right">
                          {nf(prob * 100, locale, {
                            minimumFractionDigits: 1,
                            maximumFractionDigits: 1,
                          })}
                          %
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            )
          ) : (
            /* Guided 4-Block Collection Table: Auto-assigned label, 1-click Save + Reset + Auto-Advance */
            <div className="space-y-2.5">
              {/* 4 Block Tabs */}
              <div className="grid grid-cols-4 border border-zinc-300 dark:border-zinc-600 bg-white dark:bg-[#13151a] text-[11px]">
                {COLLECT_BLOCKS.map((blk) => {
                  const blkDone = blk.slots.filter((s) => {
                    const sid = collectSlotSamples[s.id];
                    return Boolean(sid && sampleById.has(sid));
                  }).length;
                  const isBlkActive = blk.id === activeCollectBlock.id;
                  const isBlkComplete = blkDone === blk.slots.length;
                  const shortLabel =
                    blk.id === 'b1'
                      ? t.inspect.collectBlock1Short
                      : blk.id === 'b2'
                      ? t.inspect.collectBlock2Short
                      : blk.id === 'b3'
                      ? t.inspect.collectBlock3Short
                      : t.inspect.collectBlock4Short;
                  return (
                    <button
                      key={blk.id}
                      type="button"
                      onClick={() => handleSelectCollectBlock(blk)}
                      className={`px-1.5 py-1.5 border-r last:border-r-0 border-zinc-300 dark:border-zinc-600 cursor-pointer transition-colors text-left ${
                        isBlkActive
                          ? 'bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-950'
                          : 'hover:bg-zinc-100 dark:hover:bg-zinc-800/70'
                      }`}
                    >
                      <div className="font-semibold truncate">{shortLabel}</div>
                      <div
                        className={`font-mono-tabular text-[10px] ${
                          isBlkActive
                            ? 'opacity-85'
                            : isBlkComplete
                            ? 'text-emerald-600 dark:text-emerald-400 font-semibold'
                            : 'text-zinc-500 dark:text-zinc-400'
                        }`}
                      >
                        {isBlkComplete ? '✓ ' : ''}
                        {nf(blkDone, locale)}/{nf(blk.slots.length, locale)}
                      </div>
                    </button>
                  );
                })}
              </div>

              {/* Active Block Instruction Hint + Quick Top JSON Download & Project Sync */}
              <div className="p-2 border border-zinc-300 dark:border-zinc-600 bg-white dark:bg-[#13151a] text-[11px] space-y-1">
                <div className="flex flex-wrap items-center justify-between gap-1.5">
                  <span className="font-semibold text-zinc-900 dark:text-zinc-100 truncate">
                    {activeCollectBlock.id === 'b1'
                      ? t.inspect.collectBlock1Title
                      : activeCollectBlock.id === 'b2'
                      ? t.inspect.collectBlock2Title
                      : activeCollectBlock.id === 'b3'
                      ? t.inspect.collectBlock3Title
                      : t.inspect.collectBlock4Title}
                  </span>
                  <div className="flex items-center gap-1 shrink-0">
                    <button
                      type="button"
                      disabled={savedSamples.length === 0 || uploadingRepairSet}
                      onClick={handleUploadRepairSet}
                      className="flex items-center gap-1 px-2 py-0.5 text-[10px] font-semibold bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-950 hover:bg-[#F0402A] dark:hover:bg-[#F0402A] dark:hover:text-white disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer transition-colors"
                    >
                      <Send className="w-3 h-3" />
                      <span>
                        {uploadingRepairSet
                          ? t.inspect.sendingToProjectBtn
                          : t.inspect.sendToProjectBtn}
                      </span>
                    </button>
                    <button
                      type="button"
                      disabled={savedSamples.length === 0}
                      onClick={handleDownloadJson}
                      className="flex items-center gap-1 px-2 py-0.5 text-[10px] font-semibold border border-zinc-900 dark:border-zinc-300 hover:bg-zinc-900 hover:text-white dark:hover:bg-zinc-100 dark:hover:text-zinc-950 disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer transition-colors"
                    >
                      <Download className="w-3 h-3" />
                      <span>{t.inspect.downloadJson}</span>
                    </button>
                  </div>
                </div>
                <div className="text-zinc-500 dark:text-zinc-400 leading-snug">
                  {activeCollectBlock.id === 'b1'
                    ? t.inspect.collectBlock1Hint
                    : activeCollectBlock.id === 'b2'
                    ? t.inspect.collectBlock2Hint
                    : activeCollectBlock.id === 'b3'
                    ? t.inspect.collectBlock3Hint
                    : t.inspect.collectBlock4Hint}
                </div>
                {serverSyncInfo && (
                  <div className="text-[10px] font-mono-tabular text-emerald-700 dark:text-emerald-400 font-medium">
                    ✓ {t.inspect.sentToProjectPrefix}: {nf(serverSyncInfo.count, locale)} (
                    {t.inspect.mismatchesCountLabel}: {nf(serverSyncInfo.mismatches, locale)})
                  </div>
                )}
                {serverSyncError && (
                  <div className="text-[10px] text-[#F0402A] font-medium">
                    {serverSyncError}
                  </div>
                )}
                {activeCollectBlock.id === 'b4' && hasPinnedTemplate && (
                  <div className="pt-1 flex items-center justify-between gap-2 text-[#F0402A] font-medium">
                    <span>{t.inspect.collectBlock4PinWarning}</span>
                    <button
                      type="button"
                      onClick={() => {
                        handleClearTemplate();
                        handleClear();
                      }}
                      className="px-2 py-0.5 text-[10px] font-semibold bg-[#F0402A] text-white hover:bg-[#d93521] cursor-pointer shrink-0"
                    >
                      {t.inspect.collectUnpinForBlock4}
                    </button>
                  </div>
                )}
              </div>

              {/* Current Target + Single Full-Width Save & Reset Button */}
              {(() => {
                const slotSampleId = collectSlotSamples[activeCollectSlot.id];
                const slotSampleIdx =
                  slotSampleId !== undefined ? sampleIdxById.get(slotSampleId) ?? null : null;
                const slotLabelText = formatClassLabel(activeCollectSlot.label);
                return (
                  <div className="p-2 border-2 border-zinc-900 dark:border-zinc-400 bg-white dark:bg-[#13151a] space-y-2">
                    <div className="flex items-center justify-between gap-2 text-xs">
                      <div className="min-w-0 truncate">
                        <span className="text-zinc-500 dark:text-zinc-400">
                          {t.inspect.collectCurrentTarget}:{' '}
                        </span>
                        <strong className="font-mono-tabular text-[#F0402A]">
                          {activeCollectSlot.label === CNN_OOD_CLASS
                            ? t.inspect.collectNotDigitRow
                            : `${t.inspect.collectDigitPrefix} ${slotLabelText}`}
                        </strong>
                        {activeCollectSlot.totalVariants > 1 && (
                          <span className="ml-1 font-mono-tabular text-[11px] text-zinc-500 dark:text-zinc-400">
                            ({t.inspect.collectVariantOf} {activeCollectSlot.variant}/
                            {activeCollectSlot.totalVariants})
                          </span>
                        )}
                      </div>
                      {slotSampleIdx !== null && (
                        <button
                          type="button"
                          onClick={() => setInspectedSampleIdx(slotSampleIdx)}
                          className="flex items-center gap-1 px-1.5 py-0.5 text-[10px] font-medium border border-zinc-300 dark:border-zinc-600 hover:border-zinc-900 dark:hover:border-zinc-200 cursor-pointer shrink-0"
                        >
                          <Maximize2 className="w-3 h-3" />
                          <span>{t.inspect.collectInspectDone}</span>
                        </button>
                      )}
                    </div>

                    <button
                      type="button"
                      disabled={prepResult.isEmpty}
                      onClick={() => handleSaveCollectSlot(true)}
                      className="w-full flex items-center justify-center gap-1.5 px-2.5 py-2 text-xs font-semibold bg-[#F0402A] text-white hover:bg-[#d93521] disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer transition-colors"
                    >
                      {savedFlash ? (
                        <Check className="w-3.5 h-3.5 shrink-0" />
                      ) : (
                        <Plus className="w-3.5 h-3.5 shrink-0" />
                      )}
                      <span className="truncate">
                        {savedFlash
                          ? t.inspect.savedFeedback
                          : `${t.inspect.saveExample} «${slotLabelText}» + ${
                              hasPinnedTemplate ? t.inspect.resetToTemplate : t.inspect.clear
                            }`}
                      </span>
                    </button>
                  </div>
                );
              })()}

              {collectDoneCount === ALL_COLLECT_SLOTS.length && (
                <div className="px-2.5 py-1.5 border border-emerald-600 bg-emerald-50 dark:bg-emerald-950/40 text-emerald-700 dark:text-emerald-300 text-xs font-semibold text-center">
                  {t.inspect.collectAllDoneBanner}
                </div>
              )}

              {/* Structured Collection Table for Active Block */}
              <div className="border border-zinc-300 dark:border-zinc-600 bg-white dark:bg-[#13151a] divide-y divide-zinc-200 dark:divide-zinc-700 text-xs">
                {activeCollectBlock.includeOod &&
                  (() => {
                    const oodSlot = activeCollectBlock.slots[0];
                    const sid = collectSlotSamples[oodSlot.id];
                    const sample = sid ? sampleById.get(sid) : undefined;
                    const isDone = Boolean(sample);
                    const isActive = oodSlot.id === activeCollectSlot.id;
                    const isMismatch = Boolean(sample && sample.trueLabel !== sample.predictedLabel);
                    return (
                      <div className="grid grid-cols-[118px_1fr] items-center">
                        <div className="px-2 py-1 font-medium text-[11px] text-zinc-700 dark:text-zinc-200 border-r border-zinc-200 dark:border-zinc-700 truncate">
                          {t.inspect.collectNotDigitRow}
                        </div>
                        <div className="p-1">
                          <button
                            type="button"
                            onClick={() => handleSelectCollectSlot(oodSlot)}
                            className={`w-full h-6 px-2 text-[11px] font-mono-tabular font-semibold border cursor-pointer transition-colors flex items-center justify-between ${
                              isActive
                                ? 'border-2 border-[#F0402A] bg-[#F0402A]/10 text-[#F0402A]'
                                : isDone
                                ? isMismatch
                                  ? 'border-[#F0402A] bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-950'
                                  : 'border-zinc-900 dark:border-zinc-300 bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-950'
                                : 'border-zinc-300 dark:border-zinc-600 text-zinc-700 dark:text-zinc-200 hover:border-zinc-900 dark:hover:border-zinc-300'
                            }`}
                          >
                            <span>
                              {isDone ? '✓ ' : isActive ? '→ ' : ''}
                              {t.inspect.oodLabel}
                            </span>
                            {sample && (
                              <span
                                className={`text-[10px] ${
                                  isMismatch ? 'text-[#F0402A]' : 'opacity-75'
                                }`}
                              >
                                CNN: {formatClassLabel(sample.predictedLabel)}
                              </span>
                            )}
                          </button>
                        </div>
                      </div>
                    );
                  })()}

                {Array.from({ length: 10 }, (_, d) => {
                  const rowSlots = activeCollectBlock.slots.filter((s) => s.label === d);
                  return (
                    <div key={d} className="grid grid-cols-[118px_1fr] items-center">
                      <div className="px-2 py-1 font-mono-tabular font-semibold text-[11px] text-zinc-800 dark:text-zinc-200 border-r border-zinc-200 dark:border-zinc-700 flex items-center justify-between">
                        <span>
                          {t.inspect.collectDigitPrefix} {d}
                        </span>
                        <span className="text-[10px] font-normal text-zinc-400">×3</span>
                      </div>
                      <div className="p-1 grid grid-cols-3 gap-1">
                        {rowSlots.map((slot) => {
                          const sid = collectSlotSamples[slot.id];
                          const sample = sid ? sampleById.get(sid) : undefined;
                          const isDone = Boolean(sample);
                          const isActive = slot.id === activeCollectSlot.id;
                          const isMismatch = Boolean(
                            sample && sample.trueLabel !== sample.predictedLabel
                          );
                          return (
                            <button
                              key={slot.id}
                              type="button"
                              onClick={() => handleSelectCollectSlot(slot)}
                              title={
                                sample
                                  ? `${t.inspect.truePrefix}: ${slot.label} · CNN: ${formatClassLabel(sample.predictedLabel)}`
                                  : `${t.inspect.collectDigitPrefix} ${slot.label} (${slot.variant}/3)`
                              }
                              className={`h-6 px-1 text-[11px] font-mono-tabular font-semibold border cursor-pointer transition-colors flex items-center justify-center gap-1 ${
                                isActive
                                  ? 'border-2 border-[#F0402A] bg-[#F0402A]/12 text-[#F0402A]'
                                  : isDone
                                  ? isMismatch
                                    ? 'border-[#F0402A] bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-950'
                                    : 'border-zinc-900 dark:border-zinc-300 bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-950'
                                  : 'border-zinc-300 dark:border-zinc-600 text-zinc-600 dark:text-zinc-300 hover:border-zinc-900 dark:hover:border-zinc-300'
                              }`}
                            >
                              {isDone ? (
                                <>
                                  <span>{isMismatch ? '!' : '✓'}</span>
                                  <span>{slot.variant}</span>
                                </>
                              ) : (
                                <span>
                                  {isActive ? '→ ' : ''}
                                  {slot.variant}
                                </span>
                              )}
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  );
                })}
              </div>

              {/* Compact Footer: Counters + Reset Table + Download JSON */}
              <div className="flex flex-wrap items-center justify-between gap-2 pt-1 text-[11px]">
                <div className="font-mono-tabular space-x-2">
                  <span>
                    <span className="text-zinc-500 dark:text-zinc-400">
                      {t.inspect.savedCountLabel}:{' '}
                    </span>
                    <strong>{nf(savedSamples.length, locale)}</strong>
                  </span>
                  {savedSamples.length > 0 && (
                    <span className="text-[#F0402A] font-semibold">
                      · {t.inspect.mismatchesCountLabel}:{' '}
                      {nf(
                        savedSamples.filter((s) => s.trueLabel !== s.predictedLabel).length,
                        locale
                      )}
                    </span>
                  )}
                </div>

                <div className="flex items-center gap-1.5">
                  {confirmingResetPlan ? (
                    <div className="flex items-center gap-1 border border-[#F0402A] px-1.5 py-0.5">
                      <span className="text-[#F0402A] font-medium">
                        {t.inspect.collectResetPlanConfirm}
                      </span>
                      <button
                        type="button"
                        onClick={handleResetCollectPlan}
                        className="px-1.5 py-0.5 bg-[#F0402A] text-white font-semibold cursor-pointer"
                      >
                        {t.inspect.confirmYes}
                      </button>
                      <button
                        type="button"
                        onClick={() => setConfirmingResetPlan(false)}
                        className="px-1.5 py-0.5 border border-zinc-300 dark:border-zinc-600 cursor-pointer"
                      >
                        {t.inspect.confirmCancel}
                      </button>
                    </div>
                  ) : (
                    <button
                      type="button"
                      disabled={collectDoneCount === 0}
                      onClick={() => setConfirmingResetPlan(true)}
                      className="px-2 py-1 border border-zinc-300 dark:border-zinc-600 text-zinc-600 dark:text-zinc-300 hover:border-[#F0402A] hover:text-[#F0402A] disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer"
                    >
                      {t.inspect.collectResetPlan}
                    </button>
                  )}

                  <button
                    type="button"
                    disabled={savedSamples.length === 0}
                    onClick={handleDownloadJson}
                    className="flex items-center gap-1 px-2 py-1 font-medium border border-zinc-900 dark:border-zinc-400 hover:bg-zinc-900 hover:text-white dark:hover:bg-zinc-100 dark:hover:text-zinc-950 disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer"
                  >
                    <Download className="w-3 h-3" />
                    <span>{t.inspect.downloadJson}</span>
                  </button>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Block: What the CNN sees (Conv1 Feature Maps + Dynamic Hidden Neurons + Top-10 Contributions) */}
      <section className="border-2 border-zinc-900 dark:border-zinc-500 bg-white dark:bg-[#17191e] p-5 sm:p-6 space-y-5">
        <div className="flex flex-wrap items-baseline justify-between gap-3 border-b border-zinc-200 dark:border-zinc-700 pb-3">
          <h2 className="text-base font-semibold tracking-tight">{t.inspect.whatNetworkSees}</h2>
          <div className="flex flex-wrap items-center gap-4 text-xs text-zinc-500 dark:text-zinc-400">
            <span className="inline-flex items-center gap-1.5">
              <span className="w-3 h-3 inline-block bg-zinc-900 dark:bg-zinc-100" />
              {t.inspect.hiddenGridLegendPos}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-3 h-3 inline-block border border-zinc-400 dark:border-zinc-500" />
              {t.inspect.hiddenGridLegendZero}
            </span>
          </div>
        </div>

        {/* Conv1 Spatial Feature Maps */}
        <div className="space-y-2.5">
          <div className="text-xs font-semibold text-zinc-700 dark:text-zinc-300">
            {t.inspect.conv1MapsTitle} ({nf(weights.c1Channels, locale)} × 32×32)
          </div>
          <div className="grid grid-cols-4 sm:grid-cols-8 gap-2">
            {conv1SliceList.map((slice, idx) => (
              <Conv1MapThumb
                key={idx}
                index={idx}
                map32x32={slice}
                hasData={Boolean(inference)}
              />
            ))}
          </div>
        </div>

        {/* Penultimate ReLU Grid (96 or 112) + Top-10 Head Contributions */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 pt-2 border-t border-zinc-200 dark:border-zinc-700">
          <div className="lg:col-span-5 space-y-3">
            <div className="text-xs font-semibold text-zinc-700 dark:text-zinc-300">
              {t.inspect.hiddenGridTitle} (dim = {nf(weights.hiddenDim, locale)})
            </div>
            <div className="grid grid-cols-8 gap-1 max-w-[340px]">
              {Array.from({ length: weights.hiddenDim }, (_, j) => {
                const act = inference ? inference.hiddenActivations[j] : 0;
                const ratio = inference ? act / maxHiddenAct : 0;
                const isSelected = selectedHiddenIdx === j;
                const isPositive = act > 0;
                const isExpandedNeuron = weights.hiddenDim > 96 ? j >= 96 : weights.hiddenDim === 80 && j >= 64;
                return (
                  <button
                    key={j}
                    type="button"
                    onClick={() => setSelectedHiddenIdx(isSelected ? null : j)}
                    title={`h${j}: ${act.toFixed(3)}`}
                    className={`aspect-square relative border flex items-center justify-center text-[10px] font-mono-tabular cursor-pointer transition-colors ${
                      isSelected
                        ? 'border-2 border-[#F0402A]'
                        : isExpandedNeuron
                        ? 'border-zinc-900 dark:border-zinc-300'
                        : 'border-zinc-300 dark:border-zinc-600'
                    }`}
                  >
                    {isPositive && (
                      <span
                        className="absolute inset-0 bg-zinc-900 dark:bg-zinc-100 pointer-events-none"
                        style={{ opacity: 0.15 + 0.85 * ratio }}
                      />
                    )}
                    <span
                      className={`relative z-10 ${
                        isPositive && ratio > 0.55
                          ? 'text-white dark:text-zinc-950 font-semibold'
                          : 'text-zinc-600 dark:text-zinc-300'
                      }`}
                    >
                      {j}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="lg:col-span-7 space-y-3">
            <div className="flex items-baseline justify-between gap-2">
              <div className="text-xs font-semibold text-zinc-700 dark:text-zinc-300">
                {t.inspect.topContribTitle}{' '}
                <span className="font-mono-tabular text-[#F0402A]">
                  {explainedClass === CNN_OOD_CLASS
                    ? t.inspect.oodLabel
                    : `${t.inspect.selectedClassPrefix} ${nf(explainedClass, locale)}`}
                </span>
              </div>
            </div>

            {!inference ? (
              <div className="py-10 text-center text-xs text-zinc-500 dark:text-zinc-400 border border-dashed border-zinc-300 dark:border-zinc-600">
                {t.inspect.drawPrompt}
              </div>
            ) : (
              <div className="overflow-x-auto border border-zinc-300 dark:border-zinc-600">
                <table className="w-full text-xs border-collapse">
                  <thead>
                    <tr className="border-b border-zinc-300 dark:border-zinc-600 bg-zinc-50 dark:bg-[#1d2027]">
                      <th className="py-2 px-3 text-left font-semibold">{t.inspect.colNeuron}</th>
                      <th className="py-2 px-3 text-right font-semibold">{t.inspect.colActivation}</th>
                      <th className="py-2 px-3 text-right font-semibold">{t.inspect.colWeightW2}</th>
                      <th className="py-2 px-3 text-right font-semibold">{t.inspect.colContribution}</th>
                      <th className="py-2 px-3 w-36 font-semibold text-left">±</th>
                    </tr>
                  </thead>
                  <tbody>
                    {topContributions.map((c) => {
                      const isPos = c.contribution >= 0;
                      const pct = (Math.abs(c.contribution) / maxAbsContrib) * 100;
                      const isHighlighted = selectedHiddenIdx === c.neuronIdx;
                      return (
                        <tr
                          key={c.neuronIdx}
                          onClick={() => setSelectedHiddenIdx(c.neuronIdx)}
                          className={`border-b last:border-b-0 border-zinc-200 dark:border-zinc-700 cursor-pointer ${
                            isHighlighted
                              ? 'bg-zinc-100 dark:bg-zinc-700/70'
                              : 'hover:bg-zinc-50 dark:hover:bg-zinc-700/40'
                          }`}
                        >
                          <td className="py-1.5 px-3 font-mono-tabular font-medium">
                            h{c.neuronIdx}
                          </td>
                          <td className="py-1.5 px-3 font-mono-tabular text-right">
                            {nf(c.activation, locale, {
                              minimumFractionDigits: 3,
                              maximumFractionDigits: 3,
                            })}
                          </td>
                          <td className="py-1.5 px-3 font-mono-tabular text-right">
                            {nf(c.weight, locale, {
                              minimumFractionDigits: 3,
                              maximumFractionDigits: 3,
                            })}
                          </td>
                          <td className="py-1.5 px-3 font-mono-tabular text-right font-medium">
                            {c.contribution >= 0 ? '+' : ''}
                            {nf(c.contribution, locale, {
                              minimumFractionDigits: 3,
                              maximumFractionDigits: 3,
                            })}
                          </td>
                          <td className="py-1.5 px-3">
                            <div className="h-3 w-full bg-zinc-100 dark:bg-[#121317] border border-zinc-300 dark:border-zinc-600 overflow-hidden">
                              <div
                                className={`h-full ${
                                  isPos
                                    ? 'bg-zinc-900 dark:bg-zinc-100'
                                    : 'hatch-negative text-zinc-900 dark:text-zinc-100'
                                }`}
                                style={{ width: `${Math.max(2, pct)}%` }}
                              />
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      </section>

      {/* Save Example for Repair Set R (64x64, classes 0..10) */}
      <section className="border-2 border-zinc-900 dark:border-zinc-500 bg-white dark:bg-[#17191e] p-5 sm:p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-200 dark:border-zinc-700 pb-3">
          <div className="space-y-0.5">
            <h2 className="text-base font-semibold tracking-tight">{t.inspect.saveSectionTitle}</h2>
            <p className="text-[11px] text-zinc-500 dark:text-zinc-400">
              {t.inspect.browserProtectedNote}
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-3 text-xs font-mono-tabular">
            <span>
              <span className="text-zinc-500 dark:text-zinc-400">{t.inspect.savedCountLabel}: </span>
              <span className="font-semibold">{nf(savedSamples.length, locale)}</span>
            </span>
            {savedSamples.length > 0 && (
              <span className="text-[#F0402A] font-semibold">
                {t.inspect.mismatchesCountLabel}:{' '}
                {nf(
                  savedSamples.filter((s) => s.trueLabel !== s.predictedLabel).length,
                  locale
                )}
              </span>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs text-zinc-600 dark:text-zinc-300 mr-1">
              {t.inspect.trueLabelPrompt}
            </span>
            <div className="flex flex-wrap items-center border border-zinc-300 dark:border-zinc-600">
              {Array.from({ length: CNN_NUM_CLASSES }, (_, d) => (
                <button
                  key={d}
                  type="button"
                  onClick={() => setTrueLabel(d)}
                  className={`px-2.5 h-8 text-xs font-mono-tabular font-semibold border-r last:border-r-0 border-zinc-300 dark:border-zinc-600 cursor-pointer whitespace-nowrap transition-colors ${
                    trueLabel === d
                      ? 'bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-950'
                      : 'hover:bg-zinc-100 dark:hover:bg-zinc-700/60'
                  }`}
                >
                  {d === CNN_OOD_CLASS ? t.inspect.oodLabel : d}
                </button>
              ))}
            </div>

            <button
              type="button"
              disabled={prepResult.isEmpty}
              onClick={handleSave}
              className="flex items-center gap-1.5 px-4 py-2 text-xs font-semibold bg-[#F0402A] text-white hover:bg-[#d93521] disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer whitespace-nowrap shrink-0 transition-colors"
            >
              {savedFlash ? <Check className="w-3.5 h-3.5" /> : <Plus className="w-3.5 h-3.5" />}
              <span>{savedFlash ? t.inspect.savedFeedback : t.inspect.saveExample}</span>
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <input
              ref={importInputRef}
              type="file"
              accept=".json,application/json"
              onChange={handleImportFile}
              className="hidden"
            />
            <button
              type="button"
              onClick={() => importInputRef.current?.click()}
              className="flex items-center gap-1.5 px-3 py-2 text-xs font-medium border border-zinc-300 dark:border-zinc-600 hover:border-zinc-900 dark:hover:border-zinc-300 cursor-pointer whitespace-nowrap shrink-0 transition-colors"
            >
              <Upload className="w-3.5 h-3.5" />
              <span>{t.inspect.importJson}</span>
            </button>
            <button
              type="button"
              disabled={savedSamples.length === 0 || uploadingRepairSet}
              onClick={handleUploadRepairSet}
              className="flex items-center gap-1.5 px-3 py-2 text-xs font-semibold bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-950 hover:bg-[#F0402A] dark:hover:bg-[#F0402A] dark:hover:text-white disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer whitespace-nowrap shrink-0 transition-colors"
            >
              <Send className="w-3.5 h-3.5" />
              <span>
                {uploadingRepairSet
                  ? t.inspect.sendingToProjectBtn
                  : t.inspect.sendToProjectBtn}
              </span>
            </button>
            <button
              type="button"
              disabled={savedSamples.length === 0}
              onClick={handleDownloadJson}
              className="flex items-center gap-1.5 px-3 py-2 text-xs font-medium border border-zinc-900 dark:border-zinc-400 hover:bg-zinc-900 hover:text-white dark:hover:bg-zinc-100 dark:hover:text-zinc-950 disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer whitespace-nowrap shrink-0 transition-colors"
            >
              <Download className="w-3.5 h-3.5" />
              <span>{t.inspect.downloadJson}</span>
            </button>
            <button
              type="button"
              disabled={savedSamples.length === 0}
              onClick={handleCopyJson}
              className="flex items-center gap-1.5 px-3 py-2 text-xs font-medium border border-zinc-300 dark:border-zinc-600 hover:border-zinc-900 dark:hover:border-zinc-300 disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer whitespace-nowrap shrink-0 transition-colors"
            >
              {copied ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
              <span>{copied ? t.inspect.copied : t.inspect.copyJson}</span>
            </button>
            {savedSamples.length > 0 && !confirmingClearAll && (
              <button
                type="button"
                onClick={() => setConfirmingClearAll(true)}
                className="flex items-center gap-1.5 px-3 py-2 text-xs font-medium border border-zinc-300 dark:border-zinc-600 text-zinc-600 dark:text-zinc-300 hover:border-[#F0402A] hover:text-[#F0402A] cursor-pointer whitespace-nowrap shrink-0 transition-colors"
              >
                <Trash2 className="w-3.5 h-3.5" />
                <span>{t.inspect.clearSaved}</span>
              </button>
            )}
            {savedSamples.length > 0 && confirmingClearAll && (
              <div className="flex items-center gap-1.5 px-2.5 py-1.5 border-2 border-[#F0402A] bg-zinc-50 dark:bg-[#13151a] text-xs">
                <span className="font-semibold text-[#F0402A]">
                  {t.inspect.confirmClearPrompt}
                </span>
                <button
                  type="button"
                  onClick={() => {
                    onClearSamples();
                    setConfirmingClearAll(false);
                    setConfirmingRemoveId(null);
                  }}
                  className="px-2 py-0.5 font-semibold bg-[#F0402A] text-white hover:bg-[#d93521] cursor-pointer"
                >
                  {t.inspect.confirmYes}
                </button>
                <button
                  type="button"
                  onClick={() => setConfirmingClearAll(false)}
                  className="px-2 py-0.5 font-medium border border-zinc-400 dark:border-zinc-600 hover:border-zinc-900 dark:hover:border-zinc-200 cursor-pointer"
                >
                  {t.inspect.confirmCancel}
                </button>
              </div>
            )}
          </div>
        </div>

        {importNotice && (
          <div className="text-xs font-medium text-emerald-700 dark:text-emerald-400 border border-emerald-600 dark:border-emerald-500 px-3 py-2">
            {importNotice}
          </div>
        )}
        {importError && (
          <div className="text-xs font-medium text-[#F0402A] border border-[#F0402A] px-3 py-2">
            {importError}
          </div>
        )}
        {serverSyncInfo && (
          <div className="text-xs font-mono-tabular font-medium text-emerald-700 dark:text-emerald-400 border border-emerald-600 dark:border-emerald-500 px-3 py-2">
            ✓ {t.inspect.sentToProjectPrefix}: {nf(serverSyncInfo.count, locale)} (
            {t.inspect.mismatchesCountLabel}: {nf(serverSyncInfo.mismatches, locale)})
          </div>
        )}
        {serverSyncError && (
          <div className="text-xs font-medium text-[#F0402A] border border-[#F0402A] px-3 py-2">
            {serverSyncError}
          </div>
        )}

        {savedSamples.length === 0 ? (
          <div className="py-5 text-xs text-zinc-500 dark:text-zinc-400 border border-dashed border-zinc-300 dark:border-zinc-600 text-center">
            {t.inspect.savedEmpty}
          </div>
        ) : (
          <div className="space-y-2">
            <div className="text-[11px] text-zinc-500 dark:text-zinc-400 flex items-center gap-1.5">
              <Maximize2 className="w-3 h-3" />
              <span>{t.inspect.clickToEnlargeHint}</span>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
              {savedSamples.map((s, idx) => {
                const isMismatch = s.trueLabel !== s.predictedLabel;
                const isConfirming = confirmingRemoveId === s.id;
                const seqNum = savedSamples.length - idx;
                return (
                  <div
                    key={s.id}
                    onClick={() => setInspectedSampleIdx(idx)}
                    role="button"
                    tabIndex={0}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault();
                        setInspectedSampleIdx(idx);
                      }
                    }}
                    className={`group flex items-center gap-3 p-2.5 border cursor-pointer transition-colors hover:bg-zinc-50 dark:hover:bg-zinc-800/40 ${
                      isMismatch
                        ? 'border-2 border-[#F0402A]'
                        : 'border-zinc-300 dark:border-zinc-600 hover:border-zinc-900 dark:hover:border-zinc-300'
                    }`}
                  >
                    <div className="relative shrink-0">
                      <MiniInputThumb pixels={s.input64x64} />
                      <span className="absolute bottom-0.5 right-0.5 p-0.5 bg-black/75 text-white opacity-0 group-hover:opacity-100 transition-opacity pointer-events-none">
                        <Maximize2 className="w-2.5 h-2.5" />
                      </span>
                    </div>
                    <div className="flex-1 min-w-0 text-xs space-y-0.5">
                      <div className="flex items-center gap-1.5 font-mono-tabular flex-wrap">
                        <span className="text-[11px] text-zinc-400">#{seqNum}</span>
                        <span>
                          {t.inspect.truePrefix}:{' '}
                          <strong>{formatClassLabel(s.trueLabel)}</strong>
                        </span>
                        <span className="text-zinc-400">/</span>
                        <span className={isMismatch ? 'text-[#F0402A] font-semibold' : ''}>
                          {t.inspect.predictedPrefix}:{' '}
                          <strong>{formatClassLabel(s.predictedLabel)}</strong>
                        </span>
                      </div>
                      <div className="text-[11px] font-mono-tabular text-zinc-500 dark:text-zinc-400">
                        {nf((s.probabilities[s.predictedLabel] ?? 0) * 100, locale, {
                          minimumFractionDigits: 1,
                          maximumFractionDigits: 1,
                        })}
                        %{isMismatch ? ` · ${t.inspect.mismatchLabel}` : ''}
                      </div>
                    </div>
                    {isConfirming ? (
                      <div
                        className="flex flex-col items-end gap-1 shrink-0 text-[11px]"
                        onClick={(e) => e.stopPropagation()}
                      >
                        <span className="font-semibold text-[#F0402A]">
                          {t.inspect.confirmRemovePrompt}
                        </span>
                        <div className="flex items-center gap-1">
                          <button
                            type="button"
                            onClick={() => {
                              onRemoveSample(s.id);
                              setConfirmingRemoveId(null);
                            }}
                            className="px-1.5 py-0.5 font-semibold bg-[#F0402A] text-white hover:bg-[#d93521] cursor-pointer"
                          >
                            {t.inspect.confirmYes}
                          </button>
                          <button
                            type="button"
                            onClick={() => setConfirmingRemoveId(null)}
                            className="px-1.5 py-0.5 border border-zinc-400 dark:border-zinc-600 cursor-pointer"
                          >
                            {t.inspect.confirmCancel}
                          </button>
                        </div>
                      </div>
                    ) : (
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          setConfirmingRemoveId(s.id);
                        }}
                        aria-label={t.inspect.removeSample}
                        title={t.inspect.removeSample}
                        className="p-1.5 text-zinc-400 hover:text-[#F0402A] cursor-pointer shrink-0"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </section>

      {/* Enlarged Saved Sample Inspector Modal (64x64 exact scale + comparative predictions) */}
      {inspectedSampleIdx !== null && savedSamples[inspectedSampleIdx] && (
        <SavedSampleModal
          sample={savedSamples[inspectedSampleIdx]}
          seqNum={savedSamples.length - inspectedSampleIdx}
          totalCount={savedSamples.length}
          hasPrev={inspectedSampleIdx > 0}
          hasNext={inspectedSampleIdx < savedSamples.length - 1}
          onPrev={() =>
            setInspectedSampleIdx((prev) => (prev !== null && prev > 0 ? prev - 1 : prev))
          }
          onNext={() =>
            setInspectedSampleIdx((prev) =>
              prev !== null && prev < savedSamples.length - 1 ? prev + 1 : prev
            )
          }
          onClose={() => setInspectedSampleIdx(null)}
          weights={weights}
          activeStateId={activeStateId}
          t={t}
          locale={locale}
        />
      )}

      {/* Out-of-Experiment Floating Gemini Chat Widget hidden in public companion stand v4.1.0 */}
      {!chatOpen ? null : (
        <div
          ref={chatBoxRef}
          style={
            chatPos
              ? { left: `${chatPos.x}px`, top: `${chatPos.y}px` }
              : { left: '50%', bottom: '16px', transform: 'translateX(-50%)' }
          }
          className="fixed z-50 w-[340px] sm:w-[395px] max-w-[calc(100vw-24px)] max-h-[76vh] flex flex-col border-2 border-zinc-900 bg-[#181b22] text-zinc-100 dark:border-zinc-300 dark:bg-[#f1f3f6] dark:text-zinc-950 shadow-[0_18px_48px_rgba(0,0,0,0.38)]"
          role="region"
          aria-label={t.inspect.geminiChatTitle}
        >
          {/* Chat Header (Inverted & Draggable) */}
          <div className="px-3 py-2.5 border-b border-zinc-700 bg-[#11141a] dark:border-zinc-300 dark:bg-[#e5e8ee] space-y-2">
            <div
              onPointerDown={handleChatHeaderPointerDown}
              title={t.inspect.geminiDragHint}
              className={`flex items-center justify-between gap-2 select-none touch-none ${
                isDraggingChat ? 'cursor-grabbing' : 'cursor-grab'
              }`}
            >
              <div className="flex items-center gap-1.5 min-w-0">
                <GripHorizontal className="w-3.5 h-3.5 text-zinc-400 dark:text-zinc-500 shrink-0" />
                <MessageSquare className="w-3.5 h-3.5 text-[#F0402A] shrink-0" />
                <span className="text-xs font-semibold truncate">{t.inspect.geminiChatTitle}</span>
              </div>
              <div className="flex items-center gap-1 shrink-0">
                {chatPos !== null && (
                  <button
                    type="button"
                    onClick={handleResetChatPosition}
                    title={t.inspect.geminiResetPos}
                    aria-label={t.inspect.geminiResetPos}
                    className="p-1 text-zinc-400 hover:text-white dark:text-zinc-600 dark:hover:text-zinc-950 cursor-pointer"
                  >
                    <LocateFixed className="w-3.5 h-3.5" />
                  </button>
                )}
                {geminiChatHistory.length > 0 && (
                  <button
                    type="button"
                    onClick={() => setGeminiChatHistory([])}
                    title={t.inspect.geminiClearChat}
                    className="px-2 py-1 text-[11px] text-zinc-400 hover:text-[#F0402A] dark:text-zinc-600 dark:hover:text-[#F0402A] cursor-pointer"
                  >
                    {t.inspect.geminiClearChat}
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => setChatOpen(false)}
                  aria-label={t.weights.close}
                  className="p-1 text-zinc-400 hover:text-white dark:text-zinc-600 dark:hover:text-zinc-950 cursor-pointer"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>

              {/* Explicit Model Selector (no silent switching) */}
              <div className="grid grid-cols-2 border border-zinc-700 dark:border-zinc-400 bg-[#181b22] dark:bg-white text-[11px]">
                <button
                  type="button"
                  onClick={() => setGeminiModel('gemini-4-hydrogen')}
                  className={`px-2 py-1 font-medium border-r border-zinc-700 dark:border-zinc-300 cursor-pointer transition-colors truncate ${
                    geminiModel === 'gemini-4-hydrogen'
                      ? 'bg-zinc-100 text-zinc-950 dark:bg-zinc-900 dark:text-white font-semibold'
                      : 'text-zinc-400 hover:text-zinc-100 dark:text-zinc-600 dark:hover:text-zinc-950'
                  }`}
                >
                  {t.inspect.geminiModelHydrogen}
                </button>
                <button
                  type="button"
                  onClick={() => setGeminiModel('gemini-3.1-flash-lite')}
                  className={`px-2 py-1 font-medium cursor-pointer transition-colors truncate ${
                    geminiModel === 'gemini-3.1-flash-lite'
                      ? 'bg-zinc-100 text-zinc-950 dark:bg-zinc-900 dark:text-white font-semibold'
                      : 'text-zinc-400 hover:text-zinc-100 dark:text-zinc-600 dark:hover:text-zinc-950'
                  }`}
                >
                  {t.inspect.geminiModelFlashLite}
                </button>
              </div>
            </div>

            {/* Chat Feed */}
            <div className="flex-1 overflow-y-auto p-3 space-y-3 min-h-[190px] max-h-[46vh] bg-[#14171d] dark:bg-[#eaedf2]">
              {geminiChatHistory.length === 0 ? (
                <div className="p-4 border border-dashed border-zinc-700 dark:border-zinc-400 text-xs text-zinc-400 dark:text-zinc-600 text-center leading-relaxed">
                  {t.inspect.geminiEmptyChat}
                </div>
              ) : (
                geminiChatHistory.map((entry) => (
                  <div key={entry.id} className="space-y-2">
                    {/* User snapshot turn */}
                    <div className="flex items-center gap-2.5 p-2 border border-zinc-700 dark:border-zinc-300 bg-[#20242e] dark:bg-white">
                      <Pixel64Canvas
                        pixels={entry.pixels}
                        className="w-10 h-10 shrink-0 border border-zinc-500 dark:border-zinc-400 bg-black"
                      />
                      <div className="min-w-0 flex-1 text-[11px] space-y-0.5">
                        <div className="flex items-center justify-between gap-2 text-zinc-400 dark:text-zinc-500">
                          <span className="font-semibold text-zinc-100 dark:text-zinc-900">
                            {t.inspect.geminiUserSentLabel}
                          </span>
                          <span className="font-mono-tabular">{entry.timestamp}</span>
                        </div>
                        <div className="font-mono-tabular text-zinc-300 dark:text-zinc-700 truncate">
                          CNN ({entry.cnnModelId}):{' '}
                          <strong>{formatClassLabel(entry.cnnTop1)}</strong> ·{' '}
                          {nf(entry.cnnConfidence * 100, locale, {
                            minimumFractionDigits: 1,
                            maximumFractionDigits: 1,
                          })}
                          %
                        </div>
                      </div>
                    </div>

                    {/* Gemini reply */}
                    {entry.status === 'loading' && (
                      <div className="p-2.5 border border-zinc-700 dark:border-zinc-300 bg-[#20242e] dark:bg-white text-xs text-zinc-300 dark:text-zinc-700 flex items-center gap-2">
                        <Sparkles className="w-3.5 h-3.5 text-[#F0402A] animate-pulse shrink-0" />
                        <span>
                          {geminiModel === 'gemini-4-hydrogen'
                            ? t.inspect.askingGeminiBtn
                            : `${t.inspect.geminiModelFlashLite}…`}
                        </span>
                      </div>
                    )}

                    {entry.status === 'error' && (
                      <div className="p-2.5 border border-[#F0402A] bg-[#241b1e] dark:bg-white text-xs text-[#ff7362] dark:text-[#d93521] leading-relaxed space-y-2 break-words">
                        <div>{entry.error}</div>
                        <div className="flex flex-wrap items-center gap-2">
                          <button
                            type="button"
                            disabled={geminiLoading}
                            onClick={() =>
                              void runGeminiQueryWithSnapshot(
                                entry.pixels,
                                entry.cnnModelId,
                                entry.cnnTop1,
                                entry.cnnConfidence,
                                geminiModel
                              )
                            }
                            className="px-2 py-1 text-[11px] font-medium border border-zinc-500 dark:border-zinc-400 text-zinc-100 dark:text-zinc-900 hover:bg-zinc-700 dark:hover:bg-zinc-100 disabled:opacity-40 cursor-pointer"
                          >
                            {t.inspect.geminiRetryBtn}
                          </button>
                          {geminiModel === 'gemini-4-hydrogen' && (
                            <button
                              type="button"
                              disabled={geminiLoading}
                              onClick={() => {
                                setGeminiModel('gemini-3.1-flash-lite');
                                void runGeminiQueryWithSnapshot(
                                  entry.pixels,
                                  entry.cnnModelId,
                                  entry.cnnTop1,
                                  entry.cnnConfidence,
                                  'gemini-3.1-flash-lite'
                                );
                              }}
                              className="px-2 py-1 text-[11px] font-medium bg-[#F0402A] text-white hover:bg-[#d93521] disabled:opacity-40 cursor-pointer"
                            >
                              {t.inspect.geminiSwitchToLiteBtn}
                            </button>
                          )}
                        </div>
                      </div>
                    )}

                    {entry.status === 'done' && entry.result && (
                      <div className="p-2.5 border border-zinc-500 dark:border-zinc-400 bg-[#20242e] dark:bg-white text-xs space-y-2">
                        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-700 dark:border-zinc-200 pb-1.5">
                          <div className="flex items-center gap-1.5">
                            <Sparkles className="w-3.5 h-3.5 text-[#F0402A] shrink-0" />
                            <span className="font-mono-tabular font-bold text-sm text-[#ff5a45] dark:text-[#F0402A]">
                              {formatClassLabel(entry.result.predictedClass)}
                            </span>
                            <span className="font-mono-tabular text-zinc-300 dark:text-zinc-700">
                              (
                              {nf(
                                (entry.result.probabilities[entry.result.predictedClass] ?? 0) *
                                  100,
                                locale,
                                { minimumFractionDigits: 1, maximumFractionDigits: 1 }
                              )}
                              %)
                            </span>
                          </div>
                          <span className="font-mono-tabular text-[10px] text-zinc-400 dark:text-zinc-500">
                            {entry.result.model} · {nf(entry.result.latencyMs, locale)} ms
                            {entry.result.usage.totalTokens !== null
                              ? ` · ${nf(entry.result.usage.totalTokens, locale)} tok`
                              : ''}
                          </span>
                        </div>

                        {entry.result.reasoning && (
                          <p className="text-zinc-200 dark:text-zinc-800 leading-relaxed">
                            {entry.result.reasoning}
                          </p>
                        )}

                        <details className="pt-1 border-t border-zinc-700 dark:border-zinc-200">
                          <summary className="text-[11px] font-medium text-zinc-400 hover:text-zinc-100 dark:text-zinc-600 dark:hover:text-zinc-950 cursor-pointer select-none flex items-center gap-1">
                            <ChevronDown className="w-3 h-3" />
                            <span>{t.inspect.geminiProbsToggle}</span>
                          </summary>
                          <div className="mt-2 space-y-1">
                            {Array.from({ length: CNN_NUM_CLASSES }, (_, k) => {
                              const prob = entry.result?.probabilities[k] ?? 0;
                              const isTop1 = k === entry.result?.predictedClass;
                              const isOodRow = k === CNN_OOD_CLASS;
                              return (
                                <div
                                  key={k}
                                  className={`grid grid-cols-[54px_1fr_44px] items-center gap-1.5 text-[11px] ${
                                    isOodRow
                                      ? 'border-t border-zinc-700 dark:border-zinc-200 pt-1 mt-1'
                                      : ''
                                  }`}
                                >
                                  <span
                                    className={`font-mono-tabular truncate ${
                                      isTop1
                                        ? 'font-semibold text-[#ff5a45] dark:text-[#F0402A]'
                                        : 'text-zinc-400 dark:text-zinc-600'
                                    }`}
                                  >
                                    {isOodRow ? t.inspect.oodLabel : nf(k, locale)}
                                  </span>
                                  <div className="h-2 bg-zinc-700 dark:bg-zinc-200 overflow-hidden">
                                    <div
                                      className={`h-full ${
                                        isTop1
                                          ? 'bg-[#F0402A]'
                                          : 'bg-zinc-300 dark:bg-zinc-800'
                                      }`}
                                      style={{ width: `${Math.max(1, prob * 100)}%` }}
                                    />
                                  </div>
                                  <span className="font-mono-tabular text-right text-zinc-300 dark:text-zinc-700">
                                    {nf(prob * 100, locale, {
                                      minimumFractionDigits: 1,
                                      maximumFractionDigits: 1,
                                    })}
                                    %
                                  </span>
                                </div>
                              );
                            })}
                          </div>
                        </details>
                      </div>
                    )}
                  </div>
                ))
              )}
              <div ref={chatEndRef} />
            </div>

            {/* Chat Footer Action (Inverted) */}
            <div className="p-2.5 border-t border-zinc-700 bg-[#11141a] dark:border-zinc-300 dark:bg-[#e5e8ee] space-y-1.5">
              {prepResult.isEmpty && (
                <div className="text-[11px] text-zinc-400 dark:text-zinc-600 text-center">
                  {t.inspect.drawPrompt}
                </div>
              )}
              <button
                type="button"
                disabled={prepResult.isEmpty || geminiLoading || !inference}
                onClick={handleQueryGemini}
                className="w-full flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-semibold bg-zinc-100 text-zinc-950 hover:bg-white dark:bg-zinc-900 dark:text-white dark:hover:bg-zinc-800 disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer transition-colors"
              >
                <Send className="w-3.5 h-3.5" />
                <span>
                  {geminiLoading
                    ? geminiModel === 'gemini-4-hydrogen'
                      ? t.inspect.askingGeminiBtn
                      : `${t.inspect.geminiModelFlashLite}…`
                    : `${t.inspect.geminiSendCurrent} (${
                        geminiModel === 'gemini-4-hydrogen'
                          ? t.inspect.geminiModelHydrogen
                          : t.inspect.geminiModelFlashLite
                      })`}
                </span>
              </button>
            </div>
          </div>
      )}
    </div>
  );
};

interface SavedSampleModalProps {
  sample: SavedSample;
  seqNum: number;
  totalCount: number;
  hasPrev: boolean;
  hasNext: boolean;
  onPrev: () => void;
  onNext: () => void;
  onClose: () => void;
  weights: DecodedCnnWeights;
  activeStateId: string;
  t: TranslationDict;
  locale: Locale;
}

const SavedSampleModal: React.FC<SavedSampleModalProps> = ({
  sample,
  seqNum,
  totalCount,
  hasPrev,
  hasNext,
  onPrev,
  onNext,
  onClose,
  weights,
  activeStateId,
  t,
  locale,
}) => {
  const [modalGemini, setModalGemini] = useState<GeminiOpinionResult | null>(null);
  const [modalGeminiLoading, setModalGeminiLoading] = useState<boolean>(false);
  const [modalGeminiError, setModalGeminiError] = useState<string | null>(null);

  useEffect(() => {
    setModalGemini(null);
    setModalGeminiError(null);
    setModalGeminiLoading(false);
  }, [sample.id]);

  const liveInference = useMemo(
    () => runCnnInference(new Float32Array(sample.input64x64), weights),
    [sample.input64x64, weights]
  );

  const activePxCount = useMemo(
    () => sample.input64x64.reduce((acc, v) => (v > 0.08 ? acc + 1 : acc), 0),
    [sample.input64x64]
  );

  const formatClass = (k: number) =>
    k === CNN_OOD_CLASS ? t.inspect.oodLabel : nf(k, locale);

  const savedIsMismatch = sample.trueLabel !== sample.predictedLabel;
  const liveIsMismatch = sample.trueLabel !== liveInference.top1;

  const handleModalAskGemini = async () => {
    if (modalGeminiLoading) return;
    setModalGeminiLoading(true);
    setModalGeminiError(null);
    try {
      const result = await requestGeminiDigitClassification(
        sample.input64x64,
        locale,
        t.inspect.geminiHtmlError,
        t.inspect.geminiTimeoutError,
        sample.id
      );
      setModalGemini(result);
    } catch (err) {
      setModalGeminiError(err instanceof Error ? err.message : 'Gemini request failed');
    } finally {
      setModalGeminiLoading(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label={t.inspect.previewModalTitle}
    >
      <div
        className="w-full max-w-3xl max-h-[92vh] overflow-y-auto border-2 border-zinc-900 dark:border-zinc-400 bg-white dark:bg-[#17191e] text-zinc-900 dark:text-zinc-100 p-5 sm:p-6 space-y-5"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-200 dark:border-zinc-700 pb-3">
          <div className="space-y-0.5">
            <h3 className="text-base font-semibold tracking-tight">
              {t.inspect.previewModalTitle} · #{seqNum} / {nf(totalCount, locale)}
            </h3>
            <div className="text-[11px] font-mono-tabular text-zinc-500 dark:text-zinc-400">
              {sample.createdAt.slice(0, 19).replace('T', ' ')} · {t.inspect.activePxLabel}:{' '}
              {nf(activePxCount, locale)} / 4 096
            </div>
          </div>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              disabled={!hasPrev}
              onClick={onPrev}
              className="flex items-center gap-1 px-2.5 py-1.5 text-xs border border-zinc-300 dark:border-zinc-600 hover:border-zinc-900 dark:hover:border-zinc-200 disabled:opacity-35 disabled:cursor-not-allowed cursor-pointer"
            >
              <ChevronLeft className="w-3.5 h-3.5" />
              <span>{t.inspect.prevSample}</span>
            </button>
            <button
              type="button"
              disabled={!hasNext}
              onClick={onNext}
              className="flex items-center gap-1 px-2.5 py-1.5 text-xs border border-zinc-300 dark:border-zinc-600 hover:border-zinc-900 dark:hover:border-zinc-200 disabled:opacity-35 disabled:cursor-not-allowed cursor-pointer"
            >
              <span>{t.inspect.nextSample}</span>
              <ChevronRight className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={onClose}
              aria-label={t.weights.close}
              className="p-1.5 border border-zinc-300 dark:border-zinc-600 hover:border-[#F0402A] hover:text-[#F0402A] cursor-pointer ml-1"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-[260px_minmax(0,1fr)] gap-6 items-start">
          {/* Exact 64x64 Network Input zoomed 4x (256x256) */}
          <div className="space-y-3">
            <div className="border-2 border-zinc-900 dark:border-zinc-400 bg-black inline-block">
              <Pixel64Canvas pixels={sample.input64x64} className="w-[256px] h-[256px] block" />
            </div>
            <div className="grid grid-cols-1 gap-2 text-xs">
              <div className="p-2.5 border border-zinc-300 dark:border-zinc-600 flex items-center justify-between">
                <span className="text-zinc-500 dark:text-zinc-400">{t.inspect.truePrefix}</span>
                <strong className="font-mono-tabular text-sm">
                  {formatClass(sample.trueLabel)}
                </strong>
              </div>
              <div
                className={`p-2.5 border flex items-center justify-between ${
                  savedIsMismatch
                    ? 'border-[#F0402A]'
                    : 'border-zinc-300 dark:border-zinc-600'
                }`}
              >
                <span className="text-zinc-500 dark:text-zinc-400">
                  {t.inspect.savedModelPredLabel} ({sample.stateId})
                </span>
                <span
                  className={`font-mono-tabular font-semibold ${
                    savedIsMismatch ? 'text-[#F0402A]' : ''
                  }`}
                >
                  {formatClass(sample.predictedLabel)} (
                  {nf((sample.probabilities[sample.predictedLabel] ?? 0) * 100, locale, {
                    minimumFractionDigits: 1,
                    maximumFractionDigits: 1,
                  })}
                  %)
                </span>
              </div>
              <div
                className={`p-2.5 border flex items-center justify-between ${
                  liveIsMismatch
                    ? 'border-[#F0402A]'
                    : 'border-zinc-300 dark:border-zinc-600'
                }`}
              >
                <span className="text-zinc-500 dark:text-zinc-400">
                  {t.inspect.currentModelPredLabel} ({activeStateId})
                </span>
                <span
                  className={`font-mono-tabular font-semibold ${
                    liveIsMismatch ? 'text-[#F0402A]' : 'text-emerald-600 dark:text-emerald-400'
                  }`}
                >
                  {formatClass(liveInference.top1)} (
                  {nf(liveInference.confidence * 100, locale, {
                    minimumFractionDigits: 1,
                    maximumFractionDigits: 1,
                  })}
                  %)
                </span>
              </div>
            </div>

            {/* Secondary On-demand Gemini 4 Hydrogen Opinion (outside experiment) */}
            <button
              type="button"
              disabled={modalGeminiLoading}
              onClick={handleModalAskGemini}
              className="w-full flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-medium border border-zinc-400 dark:border-zinc-500 bg-zinc-50 dark:bg-[#13151a] text-zinc-700 dark:text-zinc-200 hover:border-zinc-900 dark:hover:border-zinc-200 disabled:opacity-50 disabled:cursor-not-allowed cursor-pointer transition-colors"
            >
              <MessageSquare className="w-3.5 h-3.5 text-zinc-500" />
              <span>
                {modalGeminiLoading ? t.inspect.askingGeminiBtn : t.inspect.geminiCornerBtn}
              </span>
            </button>
          </div>

          {/* Comparative 11-Class Distribution on Active Model vs Saved Model + Optional Gemini Opinion */}
          <div className="space-y-4">
            <div className="space-y-2">
              <div className="flex items-baseline justify-between gap-2 text-xs font-semibold">
                <span>{t.inspect.probsTitle}</span>
                <span className="text-[11px] font-normal text-zinc-500 dark:text-zinc-400">
                  {activeStateId}
                </span>
              </div>
              <div className="space-y-1.5">
                {Array.from({ length: CNN_NUM_CLASSES }, (_, k) => {
                  const liveProb = liveInference.probabilities[k];
                  const savedProb = sample.probabilities[k] ?? 0;
                  const isTop1 = k === liveInference.top1;
                  const isTrue = k === sample.trueLabel;
                  const isOodRow = k === CNN_OOD_CLASS;
                  return (
                    <div
                      key={k}
                      className={`grid grid-cols-[76px_1fr_92px] items-center gap-2 px-2 py-1 border ${
                        isTrue
                          ? 'border-zinc-900 dark:border-zinc-200 bg-zinc-50 dark:bg-[#13151a]'
                          : 'border-transparent'
                      } ${isOodRow ? 'border-t-zinc-300 dark:border-t-zinc-600 pt-1.5 mt-1' : ''}`}
                    >
                      <span
                        className={`font-mono-tabular text-xs font-semibold truncate ${
                          isTop1
                            ? 'text-[#F0402A]'
                            : isTrue
                            ? 'text-zinc-900 dark:text-zinc-100'
                            : 'text-zinc-600 dark:text-zinc-400'
                        }`}
                      >
                        {formatClass(k)}
                        {isTrue ? ' ★' : ''}
                      </span>
                      <div className="h-3.5 bg-zinc-200 dark:bg-zinc-700 relative overflow-hidden">
                        <div
                          className={`h-full ${
                            isTop1 ? 'bg-[#F0402A]' : 'bg-zinc-900 dark:bg-zinc-200'
                          }`}
                          style={{ width: `${Math.max(0.5, liveProb * 100)}%` }}
                        />
                      </div>
                      <span className="font-mono-tabular text-[11px] text-right">
                        {nf(liveProb * 100, locale, {
                          minimumFractionDigits: 1,
                          maximumFractionDigits: 1,
                        })}
                        %
                        {Math.abs(liveProb - savedProb) > 0.005 && (
                          <span className="text-zinc-400 ml-1">
                            ({nf(savedProb * 100, locale, { maximumFractionDigits: 0 })}%)
                          </span>
                        )}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>

            {modalGeminiError && (
              <div className="p-2.5 border border-[#F0402A] text-xs text-[#F0402A]">
                {modalGeminiError}
              </div>
            )}

            {modalGemini && (
              <div className="p-3 border border-zinc-900 dark:border-zinc-400 bg-zinc-50 dark:bg-[#13151a] space-y-2 text-xs">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-semibold flex items-center gap-1.5">
                    <Sparkles className="w-3.5 h-3.5 text-[#F0402A]" />
                    {t.inspect.geminiReasoningLabel}
                  </span>
                  <span className="font-mono-tabular text-[11px] text-zinc-500 dark:text-zinc-400">
                    {nf(modalGemini.latencyMs, locale)} ms
                    {modalGemini.usage.totalTokens !== null
                      ? ` · ${nf(modalGemini.usage.totalTokens, locale)} tok`
                      : ''}
                  </span>
                </div>
                <div className="flex items-center justify-between border-y border-zinc-200 dark:border-zinc-700 py-1.5">
                  <span className="text-zinc-500 dark:text-zinc-400">{t.inspect.top1Label}:</span>
                  <span
                    className={`font-mono-tabular font-bold ${
                      modalGemini.predictedClass !== sample.trueLabel
                        ? 'text-[#F0402A]'
                        : 'text-emerald-600 dark:text-emerald-400'
                    }`}
                  >
                    {formatClass(modalGemini.predictedClass)} (
                    {nf((modalGemini.probabilities[modalGemini.predictedClass] ?? 0) * 100, locale, {
                      minimumFractionDigits: 1,
                      maximumFractionDigits: 1,
                    })}
                    %)
                  </span>
                </div>
                {modalGemini.reasoning && (
                  <p className="text-zinc-600 dark:text-zinc-300 leading-relaxed">
                    {modalGemini.reasoning}
                  </p>
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
