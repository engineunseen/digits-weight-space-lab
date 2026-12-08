import 'dotenv/config';
import fs from 'node:fs';
import path from 'node:path';
import express from 'express';

type GenAiModule = typeof import('@google/genai');
let genAiModulePromise: Promise<GenAiModule> | null = null;
function loadGenAiModule(): Promise<GenAiModule> {
  if (!genAiModulePromise) {
    genAiModulePromise = import('@google/genai');
  }
  return genAiModulePromise;
}

function resolvePort(): number {
  const argIdx = process.argv.indexOf('--port');
  if (argIdx !== -1 && process.argv[argIdx + 1]) {
    const p = Number(process.argv[argIdx + 1]);
    if (Number.isFinite(p) && p > 0) return p;
  }
  const envPort = Number(process.env.PORT);
  const nginxPort = Number(process.env.NGINX_PORT);
  const controlPlanePort = Number(process.env.CONTROL_PLANE_PORT);
  if (
    Number.isFinite(envPort) &&
    envPort > 0 &&
    envPort !== nginxPort &&
    envPort !== controlPlanePort
  ) {
    return envPort;
  }
  const defaultPort = Number(process.env.DEFAULT_APP_PORT);
  return Number.isFinite(defaultPort) && defaultPort > 0 ? defaultPort : 3000;
}

const PORT = resolvePort();
const DEFAULT_GEMINI_MODEL = 'gemini-4-hydrogen';
const ALLOWED_GEMINI_MODELS = new Set([
  'gemini-4-hydrogen',
  'gemini-3.1-flash-lite',
]);

let cachedClientKey: string | null = null;
let cachedClient: {
  ai: InstanceType<GenAiModule['GoogleGenAI']>;
  Type: GenAiModule['Type'];
  ThinkingLevel: GenAiModule['ThinkingLevel'];
} | null = null;

async function createGeminiClient() {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey) return null;
  if (cachedClient && cachedClientKey === apiKey) {
    return cachedClient;
  }
  const { GoogleGenAI, Type, ThinkingLevel } = await loadGenAiModule();
  cachedClientKey = apiKey;
  cachedClient = {
    ai: new GoogleGenAI({
      apiKey,
      httpOptions: {
        timeout: 70000,
        headers: {
          'User-Agent': 'aistudio-build',
        },
      },
    }),
    Type,
    ThinkingLevel,
  };
  return cachedClient;
}

function getLocaleLanguageName(locale: unknown): string {
  if (locale === 'uk') return 'Ukrainian';
  if (locale === 'en') return 'English';
  return 'Russian';
}

function normalizeProbabilities(rawProbs: unknown, predictedClass: number): number[] {
  const arr = Array.isArray(rawProbs) ? rawProbs : [];
  const nums: number[] = [];
  let sum = 0;
  for (let i = 0; i < 11; i++) {
    const v = typeof arr[i] === 'number' && Number.isFinite(arr[i]) && arr[i] > 0 ? arr[i] : 0;
    nums.push(v);
    sum += v;
  }
  if (sum <= 0) {
    const fallback = new Array(11).fill(0);
    fallback[predictedClass] = 1;
    return fallback;
  }
  return nums.map((v) => v / sum);
}

async function callSingleGeminiModel(
  client: NonNullable<Awaited<ReturnType<typeof createGeminiClient>>>,
  model: string,
  imageBase64: string,
  langName: string,
  timeoutMs: number
) {
  const { ai, Type, ThinkingLevel } = client;
  const systemInstruction = [
    'You are an independent vision classifier in a scientific digit-recognition benchmark (11 classes: digits 0-9, plus Class 10 "Out of range").',
    'You receive a 64x64 grayscale image (white strokes on black background).',
    'Important domain rules:',
    '- Classes 0..9 represent a single isolated digit (upright, narrow, squashed, slanted, European 1, or Soviet/postal index style).',
    '- If the digit is drawn inside a faint or dashed rectangular postal-index cell box, ignore the rectangular/dashed frame and classify the digit inside.',
    '- Class 10 ("Out of range") represents anything that is NOT a single digit 0-9: an empty box/grid, crosses, multi-digit numbers (e.g. "10", "12"), letters, flowers, or random scribbles.',
    '- Return 11 calibrated percentage confidences (index 0..9 for digits 0..9, index 10 for Out of range) that sum to 100.',
    `- Write "reasoning" strictly in ${langName} in 1-2 concise sentences.`,
  ].join('\n');

  const promptText =
    'Classify this 64x64 input into one of 11 classes (0..9 or 10 = Out of range) and output percentage confidences for all 11 classes.';

  const config: Record<string, unknown> = {
    abortSignal: AbortSignal.timeout(timeoutMs),
    systemInstruction,
    responseMimeType: 'application/json',
    responseSchema: {
      type: Type.OBJECT,
      properties: {
        predictedClass: {
          type: Type.INTEGER,
          description: 'Top predicted class index from 0 to 10 (10 = Out of range).',
        },
        probabilities: {
          type: Type.ARRAY,
          items: { type: Type.NUMBER },
          description:
            'Exactly 11 numbers representing percentage confidences (0..100) for classes 0..9 and index 10 (Out of range), summing to 100.',
        },
        reasoning: {
          type: Type.STRING,
          description: `Brief 1-2 sentence explanation in ${langName}.`,
        },
      },
      required: ['predictedClass', 'probabilities', 'reasoning'],
    },
  };

  if (model.startsWith('gemini-4-')) {
    config.thinkingConfig = { thinkingLevel: ThinkingLevel.LOW };
  }

  return await ai.models.generateContent({
    model,
    contents: {
      parts: [
        {
          inlineData: {
            mimeType: 'image/png',
            data: imageBase64,
          },
        },
        { text: promptText },
      ],
    },
    config,
  });
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '25mb' }));

  const repairSetFilePath = path.resolve(process.cwd(), 'data', 'repair_set_R.json');

  app.get('/api/repair-set/status', (_req, res) => {
    try {
      if (!fs.existsSync(repairSetFilePath)) {
        res.json({
          exists: false,
          count: 0,
          mismatches: 0,
          savedAt: null,
          path: 'data/repair_set_R.json',
        });
        return;
      }
      const raw = fs.readFileSync(repairSetFilePath, 'utf8');
      const parsed = JSON.parse(raw) as {
        count?: unknown;
        mismatches?: unknown;
        savedAt?: unknown;
        samples?: unknown;
      };
      const samples = Array.isArray(parsed.samples) ? parsed.samples : [];
      const count = typeof parsed.count === 'number' ? parsed.count : samples.length;
      const mismatches =
        typeof parsed.mismatches === 'number'
          ? parsed.mismatches
          : samples.filter(
              (s: { trueLabel?: unknown; predictedLabel?: unknown }) =>
                typeof s?.trueLabel === 'number' &&
                typeof s?.predictedLabel === 'number' &&
                s.trueLabel !== s.predictedLabel
            ).length;
      res.json({
        exists: true,
        count,
        mismatches,
        savedAt: typeof parsed.savedAt === 'string' ? parsed.savedAt : null,
        path: 'data/repair_set_R.json',
      });
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Failed to inspect data/repair_set_R.json',
      });
    }
  });

  app.post('/api/repair-set', (req, res) => {
    const body = (req.body ?? {}) as {
      samples?: unknown;
      collectSlotSamples?: unknown;
      exportedAt?: unknown;
    };
    if (!Array.isArray(body.samples) || body.samples.length === 0) {
      res.status(400).json({ error: 'samples array must contain at least 1 example.' });
      return;
    }
    if (body.samples.length > 5000) {
      res.status(400).json({ error: 'Too many samples (max 5000).' });
      return;
    }

    const sanitizedSamples: Array<{
      id: string;
      createdAt: string;
      stateId: string;
      trueLabel: number;
      predictedLabel: number;
      probabilities: number[];
      input64x64: number[];
    }> = [];

    for (let i = 0; i < body.samples.length; i++) {
      const item = body.samples[i] as Record<string, unknown> | null;
      if (!item || !Array.isArray(item.input64x64) || item.input64x64.length !== 4096) {
        continue;
      }
      const trueLabel =
        typeof item.trueLabel === 'number' &&
        Number.isFinite(item.trueLabel) &&
        item.trueLabel >= 0 &&
        item.trueLabel <= 10
          ? Math.round(item.trueLabel)
          : 10;
      const predictedLabel =
        typeof item.predictedLabel === 'number' &&
        Number.isFinite(item.predictedLabel) &&
        item.predictedLabel >= 0 &&
        item.predictedLabel <= 10
          ? Math.round(item.predictedLabel)
          : trueLabel;
      const probs =
        Array.isArray(item.probabilities) && item.probabilities.length === 11
          ? item.probabilities.map((p) =>
              typeof p === 'number' && Number.isFinite(p) ? Number(p.toFixed(6)) : 0
            )
          : new Array(11).fill(0);
      const pixels = item.input64x64.map((v) =>
        typeof v === 'number' && Number.isFinite(v)
          ? Number(Math.min(1, Math.max(0, v)).toFixed(5))
          : 0
      );
      sanitizedSamples.push({
        id:
          typeof item.id === 'string' && item.id.length > 0
            ? item.id.slice(0, 128)
            : `srv-${Date.now()}-${i}`,
        createdAt:
          typeof item.createdAt === 'string' ? item.createdAt : new Date().toISOString(),
        stateId: typeof item.stateId === 'string' ? item.stateId.slice(0, 64) : 'baseline',
        trueLabel,
        predictedLabel,
        probabilities: probs,
        input64x64: pixels,
      });
    }

    if (sanitizedSamples.length === 0) {
      res.status(400).json({ error: 'No valid 64x64 samples found in payload.' });
      return;
    }

    const cleanSlotMap: Record<string, string> = {};
    if (
      body.collectSlotSamples &&
      typeof body.collectSlotSamples === 'object' &&
      !Array.isArray(body.collectSlotSamples)
    ) {
      for (const [k, v] of Object.entries(body.collectSlotSamples as Record<string, unknown>)) {
        if (typeof v === 'string' && k.length <= 64 && v.length <= 128) {
          cleanSlotMap[k] = v;
        }
      }
    }

    const mismatches = sanitizedSamples.filter(
      (s) => s.trueLabel !== s.predictedLabel
    ).length;
    const savedAt = new Date().toISOString();
    const payload = {
      datasetName: 'repair_set_R_v3_64x64',
      savedAt,
      inputShape: [64, 64],
      numClasses: 11,
      oodClassIndex: 10,
      normalization: '[0, 1]',
      count: sanitizedSamples.length,
      mismatches,
      collectSlotSamples: cleanSlotMap,
      samples: sanitizedSamples,
    };

    try {
      fs.mkdirSync(path.dirname(repairSetFilePath), { recursive: true });
      fs.writeFileSync(repairSetFilePath, JSON.stringify(payload), 'utf8');
      console.log(
        `[repair-set] saved ${sanitizedSamples.length} samples (${mismatches} mismatches) to data/repair_set_R.json`
      );
      res.json({
        ok: true,
        count: sanitizedSamples.length,
        mismatches,
        savedAt,
        path: 'data/repair_set_R.json',
      });
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Failed to write data/repair_set_R.json',
      });
    }
  });

  app.get('/api/health', (_req, res) => {
    res.json({
      ok: true,
      model: DEFAULT_GEMINI_MODEL,
      supportedModels: Array.from(ALLOWED_GEMINI_MODELS),
      hasGeminiKey: Boolean(process.env.GEMINI_API_KEY?.trim()),
    });
  });

  app.post('/api/gemini/classify-digit', async (req, res) => {
    const client = await createGeminiClient();
    if (!client) {
      res.status(500).json({
        error:
          'GEMINI_API_KEY is not configured in server environment (check Settings > Secrets).',
      });
      return;
    }

    const body = (req.body ?? {}) as {
      imageBase64?: unknown;
      locale?: unknown;
      model?: unknown;
    };
    if (typeof body.imageBase64 !== 'string' || body.imageBase64.trim().length < 16) {
      res.status(400).json({ error: 'Missing or invalid imageBase64 payload.' });
      return;
    }

    const requestedModel =
      typeof body.model === 'string' && ALLOWED_GEMINI_MODELS.has(body.model)
        ? body.model
        : DEFAULT_GEMINI_MODEL;

    const cleanBase64 = body.imageBase64.replace(/^data:image\/[a-zA-Z+]+;base64,/, '').trim();
    const langName = getLocaleLanguageName(body.locale);
    const t0 = performance.now();

    console.log(`[gemini] calling ${requestedModel} (b64=${cleanBase64.length})`);
    try {
      let response;
      try {
        response = await callSingleGeminiModel(
          client,
          requestedModel,
          cleanBase64,
          langName,
          28000
        );
      } catch (firstErr) {
        const firstStatus =
          typeof firstErr === 'object' && firstErr !== null && 'status' in firstErr
            ? Number((firstErr as { status?: unknown }).status)
            : 500;
        const firstElapsed = Math.round(performance.now() - t0);
        if (firstStatus === 503 && firstElapsed < 6000) {
          console.log(
            `[gemini] ${requestedModel} quick 503 (${firstElapsed}ms), retrying once after 600ms`
          );
          await new Promise((r) => setTimeout(r, 600));
          response = await callSingleGeminiModel(
            client,
            requestedModel,
            cleanBase64,
            langName,
            Math.max(12000, 28000 - firstElapsed - 600)
          );
        } else {
          throw firstErr;
        }
      }
      const latencyMs = Math.round(performance.now() - t0);
      console.log(`[gemini] ${requestedModel} ok in ${latencyMs}ms`);

      const rawText = (response.text ?? '').trim();
      if (!rawText) {
        res.status(500).json({ error: `Empty response returned by ${requestedModel}.` });
        return;
      }

      let parsed: {
        predictedClass?: unknown;
        probabilities?: unknown;
        reasoning?: unknown;
      };
      try {
        parsed = JSON.parse(rawText);
      } catch {
        res.status(500).json({
          error: `${requestedModel} returned invalid JSON output.`,
          raw: rawText.slice(0, 300),
        });
        return;
      }

      const rawClass =
        typeof parsed.predictedClass === 'number' && Number.isFinite(parsed.predictedClass)
          ? Math.round(parsed.predictedClass)
          : 10;
      const clampedClass = Math.max(0, Math.min(10, rawClass));
      const probs = normalizeProbabilities(parsed.probabilities, clampedClass);

      // Keep top1 aligned with the highest probability if valid distribution was given
      let top1 = 0;
      for (let k = 1; k < probs.length; k++) {
        if (probs[k] > probs[top1]) top1 = k;
      }

      const reasoning =
        typeof parsed.reasoning === 'string' ? parsed.reasoning.trim() : '';

      const usage = response.usageMetadata;
      res.json({
        model: requestedModel,
        predictedClass: top1,
        probabilities: probs,
        reasoning,
        latencyMs,
        usage: {
          promptTokens: usage?.promptTokenCount ?? null,
          candidatesTokens: usage?.candidatesTokenCount ?? null,
          totalTokens: usage?.totalTokenCount ?? null,
        },
      });
    } catch (err) {
      const elapsed = Math.round(performance.now() - t0);
      const rawStatus =
        typeof err === 'object' && err !== null && 'status' in err
          ? Number((err as { status?: unknown }).status)
          : 500;
      let message =
        err instanceof Error ? err.message : `Failed to call ${requestedModel} API.`;
      try {
        const parsedErr = JSON.parse(message);
        if (typeof parsedErr?.error?.message === 'string') {
          message = parsedErr.error.message;
        }
      } catch {
        // keep original message
      }
      const isTimeout =
        (err instanceof Error && (err.name === 'TimeoutError' || err.name === 'AbortError')) ||
        message.toLowerCase().includes('aborted') ||
        message.toLowerCase().includes('timeout');
      if (isTimeout) {
        message =
          body.locale === 'uk'
            ? `Модель ${requestedModel} не відповіла за 28 с (перевантажена на сервері Google). Спробуй ще раз або обери іншу модель.`
            : body.locale === 'en'
            ? `${requestedModel} did not respond within 28 s (upstream server busy). Retry or switch model.`
            : `Модель ${requestedModel} не ответила за 28 с (перегрузка на сервере Google). Попробуй ещё раз или выбери другую модель.`;
      }
      console.log(`[gemini] ${requestedModel} upstream status=${rawStatus} (${elapsed}ms): ${message}`);
      // Avoid 403/502/503/504 because proxy_intercept_errors replaces those with warmup/forbidden HTML
      const safeHttpStatus =
        rawStatus === 400 || rawStatus === 404 || rawStatus === 429 ? rawStatus : 500;
      res.status(safeHttpStatus).json({
        error: message,
        model: requestedModel,
        upstreamStatus: rawStatus,
        isTimeoutOrBusy: isTimeout || rawStatus === 503 || rawStatus === 504 || rawStatus === 429,
      });
    }
  });

  app.post('/api/gemini/weight-space-edit', async (req, res) => {
    const client = await createGeminiClient();
    if (!client) {
      res.status(500).json({ error: 'GEMINI_API_KEY is not configured in server environment.' });
      return;
    }
    const body = (req.body ?? {}) as {
      prompt?: unknown;
      systemInstruction?: unknown;
      preferredModel?: unknown;
    };
    if (typeof body.prompt !== 'string' || typeof body.systemInstruction !== 'string') {
      res.status(400).json({ error: 'Missing prompt or systemInstruction.' });
      return;
    }
    const { ai, Type, ThinkingLevel } = client;
    const modelsToTry =
      typeof body.preferredModel === 'string' && ALLOWED_GEMINI_MODELS.has(body.preferredModel)
        ? [body.preferredModel, 'gemini-3.1-flash-lite']
        : ['gemini-4-hydrogen', 'gemini-3.1-flash-lite'];

    let lastErr: unknown = null;
    for (const model of Array.from(new Set(modelsToTry))) {
      for (let attempt = 0; attempt < 2; attempt++) {
        try {
          const t0 = performance.now();
          const config: Record<string, unknown> = {
            abortSignal: AbortSignal.timeout(58000),
            systemInstruction: body.systemInstruction,
            responseMimeType: 'application/json',
            responseSchema: {
              type: Type.OBJECT,
              properties: {
                strategySummary: { type: Type.STRING },
                mechanismExplanationRu: { type: Type.STRING },
                edits: {
                  type: Type.ARRAY,
                  items: {
                    type: Type.OBJECT,
                    properties: {
                      classIdx: { type: Type.INTEGER },
                      neuronIdx: { type: Type.INTEGER },
                      deltaW: { type: Type.NUMBER },
                    },
                    required: ['classIdx', 'neuronIdx', 'deltaW'],
                  },
                },
              },
              required: ['strategySummary', 'mechanismExplanationRu', 'edits'],
            },
          };
          if (model.startsWith('gemini-4-')) {
            config.thinkingConfig = { thinkingLevel: ThinkingLevel.LOW };
          }
          const resp = await ai.models.generateContent({
            model,
            contents: body.prompt,
            config,
          });
          const latencyMs = Math.round(performance.now() - t0);
          const rawText = (resp.text ?? '').trim();
          const parsed = JSON.parse(rawText);
          res.json({
            model,
            latencyMs,
            usage: resp.usageMetadata ?? null,
            parsed,
          });
          return;
        } catch (err) {
          lastErr = err;
          console.log(
            `[gemini weight-edit] model=${model} attempt=${attempt + 1} err=${
              err instanceof Error ? err.message : String(err)
            }`
          );
          await new Promise((r) => setTimeout(r, 800));
        }
      }
    }
    res.status(500).json({
      error: lastErr instanceof Error ? lastErr.message : 'All Gemini models failed for weight-space-edit.',
    });
  });

  app.all('/api/*', (_req, res) => {
    res.status(404).json({ error: 'API route not found.' });
  });

  if (process.env.NODE_ENV !== 'production') {
    process.env.DISABLE_HMR ??= 'true';
    const viteReady = import('vite').then(({ createServer: createViteServer }) =>
      createViteServer({
        server: {
          middlewareMode: true,
          hmr: false,
          watch: process.env.DISABLE_HMR === 'true' ? null : undefined,
        },
        appType: 'spa',
      })
    );
    app.use((req, res, next) => {
      viteReady
        .then((vite) => vite.middlewares(req, res, next))
        .catch(next);
    });
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (req, res, next) => {
      if (req.path.startsWith('/api/')) return next();
      const indexFile = path.join(distDir, 'index.html');
      if (fs.existsSync(indexFile)) {
        res.sendFile(indexFile);
      } else {
        res.status(404).send('Build output not found.');
      }
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`ATDIGIT Weight-Space Lab server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
