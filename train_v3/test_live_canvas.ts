import fs from 'node:fs';
import path from 'node:path';
import {
  CnnWeightsPayload,
  decodeCnnWeightsPayload,
  runCnnInference,
} from '../src/lib/cnn64.ts';
import { preprocessGrayscaleTo64x64 } from '../src/lib/preprocess64.ts';

function drawPolyline280(
  buf: Float32Array,
  pts: Array<[number, number]>,
  strokeW: number,
  bg = 0,
  fg = 255
) {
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
      const minX = Math.max(0, Math.floor(px - rad));
      const maxX = Math.min(S - 1, Math.ceil(px + rad));
      const minY = Math.max(0, Math.floor(py - rad));
      const maxY = Math.min(S - 1, Math.ceil(py + rad));
      for (let yy = minY; yy <= maxY; yy++) {
        for (let xx = minX; xx <= maxX; xx++) {
          const d2 = (xx - px) * (xx - px) + (yy - py) * (yy - py);
          if (d2 <= r2) {
            const edge = Math.sqrt(d2) / Math.max(1, r);
            const alpha = edge < 0.78 ? 1 : Math.max(0, 1 - (edge - 0.78) / 0.25);
            const idx = yy * S + xx;
            const target = bg + (fg - bg) * alpha;
            if (fg > bg) {
              if (target > buf[idx]) buf[idx] = target;
            } else {
              if (target < buf[idx]) buf[idx] = target;
            }
          }
        }
      }
    }
  }
}

function rotatePts(pts: Array<[number, number]>, deg: number, cx = 140, cy = 140): Array<[number, number]> {
  const a = (deg * Math.PI) / 180;
  const c = Math.cos(a);
  const s = Math.sin(a);
  return pts.map(([x, y]) => [cx + (x - cx) * c - (y - cy) * s, cy + (x - cx) * s + (y - cy) * c]);
}

function makeThree(sx = 1, sy = 1): Array<[number, number]> {
  const pts: Array<[number, number]> = [];
  for (let i = 0; i <= 14; i++) {
    const a = (-Math.PI * 0.85) + (i / 14) * (Math.PI * 1.35);
    pts.push([140 + sx * 52 * Math.cos(a), 140 + sy * (-46 + 44 * Math.sin(a))]);
  }
  for (let i = 0; i <= 16; i++) {
    const a = (-Math.PI * 0.5) + (i / 16) * (Math.PI * 1.35);
    pts.push([140 + sx * 58 * Math.cos(a), 140 + sy * (46 + 52 * Math.sin(a))]);
  }
  return pts;
}

function makeFive(): Array<[number, number]> {
  const pts: Array<[number, number]> = [
    [195, 52],
    [100, 52],
    [95, 128],
    [140, 124],
    [182, 140],
    [195, 178],
    [175, 222],
    [125, 234],
    [82, 212],
  ];
  return pts;
}

function makeSeven(): Array<[number, number]> {
  return [
    [76, 62],
    [206, 62],
    [164, 145],
    [126, 236],
  ];
}

function makeEight(): Array<[number, number]> {
  const pts: Array<[number, number]> = [];
  for (let i = 0; i <= 36; i++) {
    const t = (i / 36) * Math.PI * 2;
    pts.push([140 + 48 * Math.sin(t), 140 + 88 * Math.sin(t * 0.5) * (t < Math.PI ? -1 : 1)]);
  }
  // clean figure-8 Lissajous
  const liss: Array<[number, number]> = [];
  for (let i = 0; i <= 48; i++) {
    const t = (i / 48) * Math.PI * 2;
    liss.push([140 + 52 * Math.sin(2 * t), 140 - 92 * Math.cos(t)]);
  }
  return liss;
}

function makeZero(): Array<[number, number]> {
  const pts: Array<[number, number]> = [];
  for (let i = 0; i <= 32; i++) {
    const a = (i / 32) * Math.PI * 2;
    pts.push([140 + 54 * Math.cos(a), 140 + 82 * Math.sin(a)]);
  }
  return pts;
}

function makeOne(): Array<[number, number]> {
  return [[108, 92], [146, 52], [146, 232]];
}

function makeTwo(): Array<[number, number]> {
  const pts: Array<[number, number]> = [];
  for (let i = 0; i <= 16; i++) {
    const a = -Math.PI * 0.9 + (i / 16) * (Math.PI * 1.05);
    pts.push([140 + 52 * Math.cos(a), 102 + 44 * Math.sin(a)]);
  }
  pts.push([84, 224], [198, 224]);
  return pts;
}

function makeFour(): Array<[number, number]> {
  return [[170, 56], [82, 162], [202, 162]];
}

function makeSix(): Array<[number, number]> {
  const pts: Array<[number, number]> = [];
  for (let i = 0; i <= 18; i++) {
    const a = -Math.PI * 0.35 - (i / 18) * (Math.PI * 1.0);
    pts.push([148 + 56 * Math.cos(a), 132 + 76 * Math.sin(a)]);
  }
  for (let i = 0; i <= 24; i++) {
    const a = -Math.PI + (i / 24) * (Math.PI * 2.0);
    pts.push([142 + 52 * Math.cos(a), 178 + 46 * Math.sin(a)]);
  }
  return pts;
}

function makeNine(): Array<[number, number]> {
  const pts: Array<[number, number]> = [];
  for (let i = 0; i <= 24; i++) {
    const a = (i / 24) * (Math.PI * 2.0);
    pts.push([138 + 52 * Math.cos(a), 102 + 46 * Math.sin(a)]);
  }
  pts.push([190, 102], [170, 232]);
  return pts;
}

function main() {
  const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
  const weightsFile = process.argv[2] ?? 'public/weights/v3_reference_cnn.json';
  const testRot90 = process.argv.includes('--rot90');
  const payload = JSON.parse(fs.readFileSync(path.join(root, weightsFile), 'utf-8')) as CnnWeightsPayload;
  const w = decodeCnnWeightsPayload(payload);

  const cases: Array<{ name: string; expected: number | 'OOD'; build: () => Float32Array }> = [
    {
      name: 'Clean upright 3 (stroke=18)',
      expected: 3,
      build: () => {
        const b = new Float32Array(280 * 280);
        drawPolyline280(b, makeThree(1, 1), 18);
        return b;
      },
    },
    {
      name: 'Tall NARROW 3 (Andrey bug case, sx=0.35)',
      expected: 3,
      build: () => {
        const b = new Float32Array(280 * 280);
        drawPolyline280(b, makeThree(0.35, 1.05), 16);
        return b;
      },
    },
    {
      name: 'Flat SQUASHED 3 (sy=0.42)',
      expected: 3,
      build: () => {
        const b = new Float32Array(280 * 280);
        drawPolyline280(b, makeThree(1.05, 0.42), 14);
        return b;
      },
    },
    {
      name: 'Diagonal +40 deg 3',
      expected: 3,
      build: () => {
        const b = new Float32Array(280 * 280);
        drawPolyline280(b, rotatePts(makeThree(1, 1), 40), 16);
        return b;
      },
    },
    {
      name: 'Diagonal -40 deg 5',
      expected: 5,
      build: () => {
        const b = new Float32Array(280 * 280);
        drawPolyline280(b, rotatePts(makeFive(), -40), 15);
        return b;
      },
    },
    {
      name: 'Thin 3 (stroke=8)',
      expected: 3,
      build: () => {
        const b = new Float32Array(280 * 280);
        drawPolyline280(b, makeThree(1, 1), 8);
        return b;
      },
    },
    {
      name: 'Thick 3 (stroke=28)',
      expected: 3,
      build: () => {
        const b = new Float32Array(280 * 280);
        drawPolyline280(b, makeThree(1, 1), 28);
        return b;
      },
    },
    {
      name: 'Inverted black-on-white 7 (stroke=24)',
      expected: 7,
      build: () => {
        const b = new Float32Array(280 * 280).fill(255);
        drawPolyline280(b, makeSeven(), 24, 255, 0);
        return b;
      },
    },
    {
      name: 'Clean 0',
      expected: 0,
      build: () => {
        const b = new Float32Array(280 * 280);
        drawPolyline280(b, makeZero(), 16);
        return b;
      },
    },
    {
      name: 'Dotted 0 (oval + center dot)',
      expected: 0,
      build: () => {
        const b = new Float32Array(280 * 280);
        drawPolyline280(b, makeZero(), 16);
        drawPolyline280(b, [[140, 140], [141, 141]], 10);
        return b;
      },
    },
    {
      name: 'Clean 1',
      expected: 1,
      build: () => {
        const b = new Float32Array(280 * 280);
        drawPolyline280(b, makeOne(), 16);
        return b;
      },
    },
    {
      name: 'European slanted ~30 deg 1 (Andrey screenshot 1)',
      expected: 1,
      build: () => {
        const b = new Float32Array(280 * 280);
        // Long down-left top serif flag + ~32 deg diagonal stem
        drawPolyline280(b, [[104, 134], [208, 62], [108, 224]], 18);
        return b;
      },
    },
    {
      name: 'Narrow slanted cursive 1 (Andrey screenshot 2)',
      expected: 1,
      build: () => {
        const b = new Float32Array(280 * 280);
        drawPolyline280(b, [[132, 148], [198, 56], [134, 228]], 16);
        return b;
      },
    },
    {
      name: 'Clean 2',
      expected: 2,
      build: () => {
        const b = new Float32Array(280 * 280);
        drawPolyline280(b, makeTwo(), 16);
        return b;
      },
    },
    {
      name: 'Clean 4',
      expected: 4,
      build: () => {
        const b = new Float32Array(280 * 280);
        drawPolyline280(b, makeFour(), 16);
        drawPolyline280(b, [[174, 56], [174, 228]], 16);
        return b;
      },
    },
    {
      name: 'Clean 6',
      expected: 6,
      build: () => {
        const b = new Float32Array(280 * 280);
        drawPolyline280(b, makeSix(), 16);
        return b;
      },
    },
    {
      name: 'Clean 8 (figure-8)',
      expected: 8,
      build: () => {
        const b = new Float32Array(280 * 280);
        drawPolyline280(b, makeEight(), 16);
        return b;
      },
    },
    {
      name: 'Clean 9',
      expected: 9,
      build: () => {
        const b = new Float32Array(280 * 280);
        drawPolyline280(b, makeNine(), 16);
        return b;
      },
    },
    {
      name: 'OOD Scribble 1: Ampersand "&" loop (Andrey screenshot!)',
      expected: 'OOD',
      build: () => {
        const b = new Float32Array(280 * 280);
        const pts: Array<[number, number]> = [
          [75, 220], [58, 224], [62, 190], [110, 118], [108, 60], [82, 46],
          [66, 75], [88, 130], [136, 195], [190, 212], [228, 182], [230, 128], [186, 102],
        ];
        drawPolyline280(b, pts, 18);
        return b;
      },
    },
    {
      name: 'OOD Scribble 2: Horizontal zigzag wave',
      expected: 'OOD',
      build: () => {
        const b = new Float32Array(280 * 280);
        const pts: Array<[number, number]> = [];
        for (let i = 0; i <= 8; i++) pts.push([35 + i * 26, i % 2 === 0 ? 90 : 190]);
        drawPolyline280(b, pts, 15);
        return b;
      },
    },
    {
      name: 'OOD Scribble 3: Chaotic 5-point star *',
      expected: 'OOD',
      build: () => {
        const b = new Float32Array(280 * 280);
        const pts: Array<[number, number]> = [];
        for (let i = 0; i <= 5; i++) {
          const a = -Math.PI / 2 + (i * 4 * Math.PI) / 5;
          pts.push([140 + 95 * Math.cos(a), 140 + 95 * Math.sin(a)]);
        }
        drawPolyline280(b, pts, 14);
        return b;
      },
    },
    {
      name: 'OOD Scribble 4: Hash / Grid "#"',
      expected: 'OOD',
      build: () => {
        const b = new Float32Array(280 * 280);
        drawPolyline280(b, [[105, 50], [95, 230]], 14);
        drawPolyline280(b, [[185, 50], [175, 230]], 14);
        drawPolyline280(b, [[50, 108], [230, 102]], 14);
        drawPolyline280(b, [[50, 178], [230, 172]], 14);
        return b;
      },
    },
    {
      name: 'OOD Scribble 5: Spiral coil',
      expected: 'OOD',
      build: () => {
        const b = new Float32Array(280 * 280);
        const pts: Array<[number, number]> = [];
        for (let i = 0; i <= 80; i++) {
          const t = (i / 80) * Math.PI * 5.2;
          const r = 12 + (i / 80) * 95;
          pts.push([140 + r * Math.cos(t), 140 + r * Math.sin(t)]);
        }
        drawPolyline280(b, pts, 14);
        return b;
      },
    },
    {
      name: 'OOD Out-of-range 6: Two-digit "10" (Andrey screenshot)',
      expected: 'OOD',
      build: () => {
        const b = new Float32Array(280 * 280);
        // Slanted left '1' + right '0'
        drawPolyline280(b, [[62, 130], [104, 72], [72, 224]], 16);
        const oval: Array<[number, number]> = [];
        for (let i = 0; i <= 24; i++) {
          const a = (i / 24) * Math.PI * 2;
          oval.push([186 + 44 * Math.cos(a), 148 + 64 * Math.sin(a)]);
        }
        drawPolyline280(b, oval, 16);
        return b;
      },
    },
    {
      name: 'OOD Out-of-range 7: 5-petal flower (Andrey screenshot)',
      expected: 'OOD',
      build: () => {
        const b = new Float32Array(280 * 280);
        const pts: Array<[number, number]> = [];
        for (let i = 0; i <= 90; i++) {
          const t = (i / 90) * Math.PI * 2;
          const r = 40 + 62 * Math.abs(Math.sin(2.5 * t));
          pts.push([140 + r * Math.cos(t), 140 + r * Math.sin(t)]);
        }
        drawPolyline280(b, pts, 16);
        drawPolyline280(b, [[140, 140], [141, 141]], 20);
        return b;
      },
    },
  ];

  if (testRot90) {
    cases.push({
      name: 'Sideways +90 deg 3',
      expected: 3,
      build: () => {
        const b = new Float32Array(280 * 280);
        drawPolyline280(b, rotatePts(makeThree(1, 1), 90), 16);
        return b;
      },
    });
  }

  console.log(`\n=== Live 280x280 Canvas Stress Test on ${weightsFile} ===`);
  let pass = 0;
  for (const c of cases) {
    const raw = c.build();
    const prep = preprocessGrayscaleTo64x64(raw, 280, 280);
    const res = runCnnInference(prep.input64x64, w);
    const predStr = res.isOod ? 'OOD' : String(res.top1);
    const ok = String(c.expected) === predStr;
    if (ok) pass++;
    console.log(
      `  [${ok ? 'PASS' : 'FAIL'}] ${c.name.padEnd(54)} | exp=${String(c.expected).padEnd(3)} got=${predStr.padEnd(3)} (${(res.confidence * 100).toFixed(1)}%, pOOD=${(res.oodProbability * 100).toFixed(1)}%)`
    );
  }
  console.log(`Passed ${pass}/${cases.length} interactive canvas stress tests.`);
}

main();
