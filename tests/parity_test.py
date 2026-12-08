#!/usr/bin/env python3
"""
Cross-runtime parity test between Python and TypeScript (src/lib/preprocess.ts + src/lib/mlp.ts).
Tests >= 120 samples (60 synthetic 280x280 strokes + 60 MNIST test samples).
Verifies:
  1. max |logit_py - logit_js| <= 1e-4
  2. 100% argmax agreement
"""

import array
import base64
import gzip
import json
import math
import os
import random
import struct
import subprocess
import sys


def decode_f32_b64(b64_str: str) -> list[float]:
    raw = base64.b64decode(b64_str)
    arr = array.array("f")
    arr.frombytes(raw)
    if sys.byteorder != "little":
        arr.byteswap()
    return list(arr)


def preprocess_grayscale_to_mnist_28x28(gray: list[float], width: int, height: int) -> list[float]:
    threshold = 0.002
    min_x = width
    min_y = height
    max_x = -1
    max_y = -1

    for y in range(height):
        row = y * width
        for x in range(width):
            if gray[row + x] > threshold:
                if x < min_x:
                    min_x = x
                if x > max_x:
                    max_x = x
                if y < min_y:
                    min_y = y
                if y > max_y:
                    max_y = y

    out = [0.0] * 784
    if max_x < min_x or max_y < min_y:
        return out

    crop_w = max_x - min_x + 1
    crop_h = max_y - min_y + 1
    scale = 20.0 / max(crop_w, crop_h)
    # Match JS Math.round (half towards +infinity)
    target_w = min(20, max(1, math.floor(crop_w * scale + 0.5)))
    target_h = min(20, max(1, math.floor(crop_h * scale + 0.5)))

    patch = [0.0] * (target_w * target_h)
    total_mass = 0.0
    sum_x = 0.0
    sum_y = 0.0

    def sample(x: int, y: int) -> float:
        if x < 0 or x >= width or y < 0 or y >= height:
            return 0.0
        return gray[y * width + x]

    for dy in range(target_h):
        sy = ((dy + 0.5) * crop_h) / target_h - 0.5 + min_y
        y0 = math.floor(sy)
        y1 = y0 + 1
        wy = sy - y0
        for dx in range(target_w):
            sx = ((dx + 0.5) * crop_w) / target_w - 0.5 + min_x
            x0 = math.floor(sx)
            x1 = x0 + 1
            wx = sx - x0

            v00 = sample(x0, y0)
            v10 = sample(x1, y0)
            v01 = sample(x0, y1)
            v11 = sample(x1, y1)

            v = (1.0 - wy) * ((1.0 - wx) * v00 + wx * v10) + wy * ((1.0 - wx) * v01 + wx * v11)
            patch[dy * target_w + dx] = v
            total_mass += v
            sum_x += dx * v
            sum_y += dy * v

    com_x = (sum_x / total_mass) if total_mass > 0 else (target_w - 1) / 2.0
    com_y = (sum_y / total_mass) if total_mass > 0 else (target_h - 1) / 2.0

    offset_x = max(0, min(28 - target_w, math.floor(13.5 - com_x + 0.5)))
    offset_y = max(0, min(28 - target_h, math.floor(13.5 - com_y + 0.5)))

    for dy in range(target_h):
        oy = dy + offset_y
        for dx in range(target_w):
            ox = dx + offset_x
            val = min(1.0, max(0.0, patch[dy * target_w + dx]))
            # Pack/unpack float32 to match Math.fround
            out[oy * 28 + ox] = struct.unpack("<f", struct.pack("<f", val))[0]

    return out


def run_mlp_inference(x: list[float], w1: list[float], b1: list[float], w2: list[float], b2: list[float]) -> tuple[list[float], int]:
    hidden = [0.0] * 64
    for j in range(64):
        s = b1[j]
        row = j * 784
        for i in range(784):
            xi = x[i]
            if xi != 0.0:
                s += xi * w1[row + i]
        hidden[j] = s if s > 0.0 else 0.0

    logits = [0.0] * 10
    for k in range(10):
        s = b2[k]
        row = k * 64
        for j in range(64):
            hj = hidden[j]
            if hj != 0.0:
                s += hj * w2[row + j]
        logits[k] = s

    top1 = max(range(10), key=lambda k: logits[k])
    return logits, top1


def draw_line(buf: list[float], w: int, h: int, x0: float, y0: float, x1: float, y1: float, radius: float) -> None:
    steps = max(2, int(math.hypot(x1 - x0, y1 - y0) * 2))
    r2 = radius * radius
    min_x = max(0, int(min(x0, x1) - radius - 2))
    max_x = min(w - 1, int(max(x0, x1) + radius + 2))
    min_y = max(0, int(min(y0, y1) - radius - 2))
    max_y = min(h - 1, int(max(y0, y1) + radius + 2))
    for s in range(steps + 1):
        t = s / steps
        cx = x0 + (x1 - x0) * t
        cy = y0 + (y1 - y0) * t
        for py in range(max(min_y, int(cy - radius - 1)), min(max_y + 1, int(cy + radius + 2))):
            for px in range(max(min_x, int(cx - radius - 1)), min(max_x + 1, int(cx + radius + 2))):
                d2 = (px - cx) ** 2 + (py - cy) ** 2
                if d2 <= r2:
                    alpha = min(1.0, max(0.0, 1.0 - (math.sqrt(d2) / radius) ** 4))
                    idx = py * w + px
                    if alpha > buf[idx]:
                        buf[idx] = alpha


def generate_synthetic_280(rng: random.Random) -> list[float]:
    w, h = 280, 280
    buf = [0.0] * (w * h)
    cx = rng.uniform(70, 210)
    cy = rng.uniform(70, 210)
    scale = rng.uniform(35, 95)
    radius = rng.uniform(6.0, 14.0)
    segments = rng.randint(2, 5)
    px, py = cx + rng.uniform(-scale, scale), cy + rng.uniform(-scale, scale)
    for _ in range(segments):
        nx = cx + rng.uniform(-scale, scale)
        ny = cy + rng.uniform(-scale, scale)
        draw_line(buf, w, h, px, py, nx, ny, radius)
        px, py = nx, ny
    return buf


def read_mnist_test_images(gz_path: str, count: int) -> list[list[float]]:
    with gzip.open(gz_path, "rb") as f:
        raw = f.read()
    magic, total, rows, cols = struct.unpack(">IIII", raw[:16])
    assert magic == 2051 and rows == 28 and cols == 28
    images = []
    offset = 16
    for idx in range(min(count, total)):
        img = [b / 255.0 for b in raw[offset + idx * 784 : offset + (idx + 1) * 784]]
        images.append(img)
    return images


def upscale_28_to_280(img28: list[float]) -> list[float]:
    out = [0.0] * (280 * 280)
    for y in range(280):
        sy = y // 10
        row_out = y * 280
        row_in = sy * 28
        for x in range(280):
            out[row_out + x] = img28[row_in + (x // 10)]
    return out


def main() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    weights_path = os.path.join(root, "public", "weights", "baseline_mlp.json")
    mnist_test_path = os.path.join(root, "data", "raw", "t10k-images-idx3-ubyte.gz")

    with open(weights_path, "r", encoding="utf-8") as f:
        weights_json = json.load(f)

    layers = weights_json["layers"]
    w1 = decode_f32_b64(layers["W1"]["data_b64"])
    b1 = decode_f32_b64(layers["b1"]["data_b64"])
    w2 = decode_f32_b64(layers["W2"]["data_b64"])
    b2 = decode_f32_b64(layers["b2"]["data_b64"])

    rng = random.Random(20261112)
    samples: list[dict] = []

    for i in range(60):
        samples.append({"kind": "synthetic_280", "width": 280, "height": 280, "gray": generate_synthetic_280(rng)})

    mnist_imgs = read_mnist_test_images(mnist_test_path, 60)
    for idx, img28 in enumerate(mnist_imgs):
        samples.append({"kind": "mnist_upscaled_280", "width": 280, "height": 280, "gray": upscale_28_to_280(img28)})

    py_results = []
    for s in samples:
        x28 = preprocess_grayscale_to_mnist_28x28(s["gray"], s["width"], s["height"])
        logits, top1 = run_mlp_inference(x28, w1, b1, w2, b2)
        py_results.append({"logits": logits, "top1": top1})

    # Run Node/TypeScript parity helper against actual src/lib/preprocess.ts and src/lib/mlp.ts
    node_script = """
import fs from 'node:fs';
import path from 'node:path';
import { preprocessGrayscaleToMnist28x28 } from './src/lib/preprocess.ts';
import { decodeWeightsPayload, runMlpInference } from './src/lib/mlp.ts';

const weightsPayload = JSON.parse(fs.readFileSync(path.resolve('public/weights/baseline_mlp.json'), 'utf-8'));
const weights = decodeWeightsPayload(weightsPayload);
const input = JSON.parse(fs.readFileSync(0, 'utf-8'));

const out = input.map((s) => {
  const prep = preprocessGrayscaleToMnist28x28(s.gray, s.width, s.height);
  const res = runMlpInference(prep.input28x28, weights);
  return { logits: Array.from(res.logits), top1: res.top1 };
});
process.stdout.write(JSON.stringify(out));
"""
    proc = subprocess.run(
        ["npx", "tsx", "--input-type=module", "-e", node_script],
        input=json.dumps(samples),
        text=True,
        capture_output=True,
        cwd=root,
        check=True,
    )
    js_results = json.loads(proc.stdout)

    assert len(py_results) == len(js_results) == 120
    max_logit_diff = 0.0
    sum_logit_diff = 0.0
    total_logits = 0
    argmax_matches = 0

    for idx, (py_r, js_r) in enumerate(zip(py_results, js_results)):
        if py_r["top1"] == js_r["top1"]:
            argmax_matches += 1
        for k in range(10):
            diff = abs(py_r["logits"][k] - js_r["logits"][k])
            if diff > max_logit_diff:
                max_logit_diff = diff
            sum_logit_diff += diff
            total_logits += 1

    mean_logit_diff = sum_logit_diff / total_logits
    argmax_rate = argmax_matches / len(samples)

    print(f"Parity samples tested: {len(samples)} (60 synthetic 280x280 + 60 MNIST upscaled 280x280)")
    print(f"Max |logit_py - logit_js|: {max_logit_diff:.3e} (threshold <= 1.000e-04)")
    print(f"Mean |logit_py - logit_js|: {mean_logit_diff:.3e}")
    print(f"Argmax agreement: {argmax_matches}/{len(samples)} ({argmax_rate * 100:.2f}%)")

    assert max_logit_diff <= 1e-4, f"Logit diff {max_logit_diff} exceeded 1e-4"
    assert argmax_matches == len(samples), f"Argmax mismatch: {argmax_matches}/{len(samples)}"
    print("PARITY TEST PASSED")


if __name__ == "__main__":
    main()
