import crypto from 'node:crypto';
import {
  CnnWeightsPayload,
  decodeCnnWeightsPayload,
  runCnnInference,
} from '../src/lib/cnn64.ts';
import { preprocessGrayscaleTo64x64 } from '../src/lib/preprocess64.ts';
import { ExperimentResultsV3, ModelManifest } from '../src/types/manifest.ts';

function drawPolyline280(buf: Float32Array, pts: Array<[number, number]>, strokeW: number) {
  const S = 280;
  const r = strokeW * 0.5;
  const r2 = r * r;
  const rad = Math.ceil(r + 1.5);
  for (let p = 0; p < pts.length - 1; p++) {
    const [x0, y0] = pts[p];
    const [x1, y1] = pts[p + 1];
    const dist = Math.hypot(x1 - x0, y1 - y0);
    const steps = Math.max(4, Math.ceil(dist * 1.2));
    for (let s = 0; s <= steps; s++) {
      const t = s / steps;
      const px = x0 + (x1 - x0) * t;
      const py = y0 + (y1 - y0) * t;
      for (let yy = Math.max(0, Math.floor(py - rad)); yy <= Math.min(S - 1, Math.ceil(py + rad)); yy++) {
        for (let xx = Math.max(0, Math.floor(px - rad)); xx <= Math.min(S - 1, Math.ceil(px + rad)); xx++) {
          const d2 = (xx - px) * (xx - px) + (yy - py) * (yy - py);
          if (d2 <= r2) {
            const edge = Math.sqrt(d2) / Math.max(1, r);
            const alpha = edge < 0.78 ? 1 : Math.max(0, 1 - (edge - 0.78) / 0.25);
            const idx = yy * S + xx;
            if (alpha * 255 > buf[idx]) buf[idx] = alpha * 255;
          }
        }
      }
    }
  }
}

function makeThree(sx = 1, sy = 1): Array<[number, number]> {
  const pts: Array<[number, number]> = [];
  for (let i = 0; i <= 14; i++) {
    const a = -Math.PI * 0.85 + (i / 14) * (Math.PI * 1.35);
    pts.push([140 + sx * 52 * Math.cos(a), 94 + sy * 44 * Math.sin(a)]);
  }
  for (let i = 0; i <= 16; i++) {
    const a = -Math.PI * 0.5 + (i / 16) * (Math.PI * 1.35);
    pts.push([140 + sx * 58 * Math.cos(a), 186 + sy * 52 * Math.sin(a)]);
  }
  return pts;
}

function rotatePts(pts: Array<[number, number]>, deg: number): Array<[number, number]> {
  const a = (deg * Math.PI) / 180;
  const c = Math.cos(a);
  const s = Math.sin(a);
  return pts.map(([x, y]) => [140 + (x - 140) * c - (y - 140) * s, 140 + (x - 140) * s + (y - 140) * c]);
}

async function fetchJson<T>(url: string): Promise<{ data: T; rawText: string }> {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`${url} returned HTTP ${resp.status}`);
  const rawText = await resp.text();
  if (rawText.trimStart().startsWith('<')) throw new Error(`${url} returned HTML instead of JSON`);
  return { data: JSON.parse(rawText) as T, rawText };
}

async function main() {
  const baseUrl = process.argv[2] ?? 'http://127.0.0.1:3000';
  console.log(`Verifying live Stand 3.2 HTTP endpoints at ${baseUrl}...`);

  const homeResp = await fetch(baseUrl);
  if (!homeResp.ok) throw new Error(`GET / returned HTTP ${homeResp.status}`);
  const homeHtml = await homeResp.text();
  if (!homeHtml.includes('Unseen Engine') && !homeHtml.includes('Weight-Space Lab')) {
    throw new Error('Root HTML title mismatch');
  }

  const { data: manifest } = await fetchJson<ModelManifest>(`${baseUrl}/manifest.json`);
  if (manifest.schemaVersion !== '3.2' || manifest.states.length !== 7) {
    throw new Error(`Unexpected manifest schemaVersion=${manifest.schemaVersion} states=${manifest.states.length}`);
  }

  const { data: results } = await fetchJson<ExperimentResultsV3>(`${baseUrl}/results.json`);
  if (results.schemaVersion !== '3.1' && results.schemaVersion !== '3.2') {
    throw new Error(`Unexpected results schemaVersion=${results.schemaVersion}`);
  }

  const probes: Array<{ name: string; buf: Float32Array }> = [
    {
      name: 'slavic1_30deg',
      buf: (() => {
        const b = new Float32Array(280 * 280);
        drawPolyline280(b, [[112, 128], [190, 62], [116, 224]], 18);
        return b;
      })(),
    },
    {
      name: 'dotted0',
      buf: (() => {
        const b = new Float32Array(280 * 280);
        const pts: Array<[number, number]> = [];
        for (let i = 0; i <= 32; i++) {
          const a = (i / 32) * Math.PI * 2;
          pts.push([140 + 48 * Math.cos(a), 140 + 78 * Math.sin(a)]);
        }
        drawPolyline280(b, pts, 18);
        drawPolyline280(b, [[140, 140], [141, 140]], 14);
        return b;
      })(),
    },
    {
      name: 'narrow3',
      buf: (() => {
        const b = new Float32Array(280 * 280);
        drawPolyline280(b, makeThree(0.35, 1.05), 16);
        return b;
      })(),
    },
    {
      name: 'diag40_3',
      buf: (() => {
        const b = new Float32Array(280 * 280);
        drawPolyline280(b, rotatePts(makeThree(1, 1), 40), 16);
        return b;
      })(),
    },
    {
      name: 'scribble_amp',
      buf: (() => {
        const b = new Float32Array(280 * 280);
        drawPolyline280(
          b,
          [
            [75, 220], [58, 224], [62, 190], [110, 118], [108, 60], [82, 46],
            [66, 75], [88, 130], [136, 195], [190, 212], [228, 182], [230, 128], [186, 102],
          ],
          18
        );
        return b;
      })(),
    },
    {
      name: 'rot90_3',
      buf: (() => {
        const b = new Float32Array(280 * 280);
        drawPolyline280(b, rotatePts(makeThree(1, 1), 90), 16);
        return b;
      })(),
    },
  ];

  const requiredIds = new Set([
    'baseline',
    'exp_llm_direct',
    'exp_llm_interactive',
    'exp_llm_interactive_plus',
    'exp_cwsr',
    'exp_growth',
    'exp_sgd',
  ]);
  let liveSlots = 0;

  for (const st of manifest.states) {
    if (!st.available || !st.weightsFile) {
      if (requiredIds.has(st.id)) {
        throw new Error(`Expected slot ${st.slotOrder} (${st.id}) to be live and available`);
      }
      console.log(`  [QUEUED] ${st.id.padEnd(22)} (pending execution in chronological order)`);
      continue;
    }
    liveSlots++;
    const { data: wPayload, rawText } = await fetchJson<CnnWeightsPayload>(`${baseUrl}${st.weightsFile}`);
    const sha = crypto.createHash('sha256').update(Buffer.from(rawText, 'utf-8')).digest('hex');
    if (st.weightsSha256 && sha !== st.weightsSha256) {
      throw new Error(`SHA-256 mismatch for ${st.weightsFile}`);
    }
    const w = decodeCnnWeightsPayload(wPayload);
    const summary = probes
      .map((p) => {
        const prep = preprocessGrayscaleTo64x64(p.buf, 280, 280);
        const res = runCnnInference(prep.input64x64, w);
        return `${p.name}=${res.isOod ? 'Out' : res.top1}(${(res.confidence * 100).toFixed(0)}%)`;
      })
      .join(' ');
    console.log(`  [OK] ${st.id.padEnd(24)} h=${w.hiddenDim} sha=${sha.slice(0, 10)} | ${summary}`);
  }
  console.log(`All Stand 3.2 live HTTP + SHA-256 + inference checks passed (${liveSlots}/${manifest.states.length} live slots).`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
