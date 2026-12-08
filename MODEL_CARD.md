# Model Card — UNSEEN ENGINE × ATDIGIT 64×64 CNN & 7-Slot Repair Set R Benchmark (v4.0.9)

- **Base Model ID**: `cnn-64-11-ref3` (Slot 1 · Base CNN)
- **Organization**: UNSEEN ENGINE (NVIDIA Inception) × ATDIGIT Research Lab (`Andrii G. Turtsevych`, ORCID `0009-0006-3537-2332`)
- **Architecture**: `CNN-DS (Conv1 1→16, 3×3 stride 2 → MaxPool2 → DW/PW 16→32 → MaxPool2 → DW/PW 32→48 → MaxPool4 → Flatten 768 → FC1 768→96 ReLU → W_head 96→11 Softmax)`
- **Classes (`11`)**: Single digits `0–9` + Class `10` `"Out of range"` (native out-of-distribution rejection)
- **Parameters**: `77,611` (`convBackbone: 2,720`, `fc1: 73,824`, `head: 1,067` with `1,056` weight synapses + `11` biases; Slot 6 `+16 Growth` expands `h: 96→112` to `90,091` parameters)

---

## Datasets & Preprocessing

1. **Nominal & Multi-Domain Stream (Base CNN Training, `seed = 42`)**:
   - **MNIST (`28×28` upsampled to `64×64`)** + **Fashion-MNIST** blind OOD verification (Y. LeCun et al., 1998).
   - **Splits**: `55,000` train / `5,000` validation / `10,000` held-out test per domain (`clean`, `narrow`, `squashed`, `wide`, `rot45` up to `±58°`, `shear`, `thin`, `thick`).
   - **Class 10 `"Out of range"`**: `12,000` canvas-matched scribbles, multi-digit pairs, petals, and gratings per epoch; blind evaluation on `1,000` held-out spirograph/knot blind OOD + `1,000` noise OOD (`seed = 99911`).
2. **Adversarial Postal-Index Benchmark — `Repair Set R` (`data/repair_set_R.json`, `n = 130`)**:
   - **Four Blocks**: `b1` (crisp 100% dashed frame), `b2` (semi-transparent 55%/25% variable dash), `b3` (freehand dashed frame), `b4` (bare angular postal digits without frame).
   - **Zero-Leakage Chronological Split**: Variants `1–2` → `R_train (n = 82)`; Variants `3+` → strictly held-out `R_test (n = 48: b1=11, b2=12, b3=12, b4=13)`.
3. **Canonical Canvas Normalization**:
   - Auto-polarity detection + min-stroke noise gate + aspect-preserving `44×44` crop centered by center of mass (`COM`) inside `[0, 1]` `64×64`. (Note: `280→44×44` downsampling maps `3–4px` brush strokes to `~0.65–0.85px` sub-pixel traces, interacting with integer `Math.round` COM shifts ahead of stride-2 `Conv1`.)

---

## Verified Weight Artifacts & SHA-256 Digests (`public/manifest.json`)

| Slot | Model ID & Label | File | Size | SHA-256 |
|---:|---|---|---:|---|
| 1 | `baseline` · `1. Base CNN` | `public/weights/v3_reference_cnn.json` | `415,028` B | `29ea83ccbd7f0f46820b3e77f9fd77fb0a9413f954f8abce62046f4ab1d9fc2a` |
| 2 | `exp_llm_direct` · `2. Gemini 4 Hydrogen` | `public/weights/v3_r_llm_direct.json` | `415,027` B | `bad3dec865599a7013ff507984d4fd9ae186b94ce5a682f76e783252e4b2772` |
| 3 | `exp_llm_interactive` · `3. Interactive R1` | `public/weights/v3_r_llm_interactive.json` | `415,027` B | `2ebf11aec2db949aae3f01513fda03059e155921a40b6269e13c668b7290beb7` |
| 4 | `exp_llm_interactive_plus` · `4. Interactive R2+` | `public/weights/v3_r_llm_interactive_plus.json` | `415,027` B | `f79baf98ba323aa588a270f412cb80a8ab5d7c4c5cdbe6ebe518543f1fbe9f3f` |
| 5 | `exp_cwsr` · `5. CWSR P_⊥` | `public/weights/v3_r_cwsr.json` | `415,027` B | `d3fe4d82725fa09579623b77a193947a18b2a556ab4df81134de38bff111b33c` |
| 6 | `exp_growth` · `6. +16 Growth` | `public/weights/v3_r_growth.json` | `481,593` B | `e90f4f2cee58bdacb557a59c7fb4ce7b46dbacfdfe7c23f0c7e940401d84976f` |
| 7 | `exp_sgd` · `7. SGD Fine-Tune` | `public/weights/v3_r_sgd.json` | `415,027` B | `e76ad2ffff10246fc0327eb95ec854152d8ff8f2025187d66679b435b55668b6` |

*(Dataset `data/repair_set_R.json`: `130` samples, `6,053,242` B. Official MNIST `.gz` hashes recorded in `data/hashes.json`.)*

---

## Complete Two-Stage Benchmark Results (`R_test n = 48`, `MNIST 10k`, `Blind OOD 1k`)

| Slot | Method | `ΔW` | `R_test` | `Flips (+ / -)` | `McNemar p` | `b1/b2/b3/b4` | `MNIST 10k` | `Rot ±45°` | `Blind OOD` | Time |
|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 1 | `1. Base CNN` | `0` | `10.4% (5/48)` | `—` | `—` | `9/8/17/8%` | `96.71%` | `92.15%` | `88.8%` | `745.1 s` (base) |
| 2 | `2. Gemini 4 Hydrogen` (`0 SGD`) | `78` | `56.3% (27/48)` | `+23 / -1` | `2.98e-6` | `64/42/50/69%` | `97.39%` | `—` | `52.9%` | `0 SGD` |
| 3 | `3. Interactive R1` (`0 SGD`) | `97` | `60.4% (29/48)` | `+25 / -1` | `8.05e-7` | `73/50/50/69%` | `96.29%` | `—` | `57.7%` | `0 SGD` |
| 4 | `4. Interactive R2+` **[0-SGD Leader]** | `117` | **`68.8% (33/48)`** | **`+28 / -0`** | **`7.45e-9`** | `91/50/67/69%` | `96.29%` | `—` | `65.8%` | `0 SGD` |
| 5 | `5. CWSR P_⊥` (`0 SGD`, `r=3/96`) | `420` | `50.0% (24/48)` | `+19 / -0` | `3.81e-6` | `36/58/42/62%` | `95.87%` | `—` | **`85.7%`** | **`52 ms`** |
| 6 | `6. +16 Growth` (Frozen Base) | `12,480` | `75.0% (36/48)` | `+32 / -1` | `7.92e-9` | `64/75/75/85%` | `96.93%` | **`92.0%`** | **`87.2%`** | `6.21 s` |
| 7 | `7. Full SGD` **[Overall Leader]** | `68,971` | **`83.3% (40/48)`** | `+37 / -2` | `2.84e-9` | `82/75/92/85%` | `97.01%` | `87.1%` | `81.6%` | `62.87 s` |

### Key Mechanistic Findings & Failure Boundary Decomposition

1. **Exact Failure Decomposition (`10.4% → 83.3%`)**:
   - `+58.4 pp` (`10.4% → 68.8%`) is purely linear-head calibration inside `W_head` (`117` weights edited, `0 SGD`, `0.15%` of network parameters).
   - `+6.2 pp` (`68.8% → 75.0%`) stems from `FC1` ReLU capacity unlocked via frozen-base `+16 Growth` (`87.2%` Blind OOD, `92.0%` `Rot ±45°`).
   - Only the final `+8.3 pp` (`75.0% → 83.3%`) requires unfreezing `Conv1–Conv3`, incurring measurable safety cost (`Blind OOD 81.6%`, `Rot ±45° 87.1%`, `MNIST` churn `+134 / -104` flips).
2. **Causal Circuits Audited Directly in `W_head`**:
   - Negative `w0[65] = -0.37`, `w0[60] = -0.33`, `w0[62]`, `w0[17]` suppressed boxed `"0"` in favor of Class-10 OOD/Class-8 attractors; zeroing/flipping them immediately recovered `b1 = 91%`.
   - `w6[84]` rescued bare angular postal `"6"` (`b4 = 69%`).
   - Naive `w7[61]+` broke Class-10 OOD rejection on Cyrillic letter `"П"`; gating pure OOD units `j15/j75/j87` lifted `Blind OOD` (`57.7% → 65.8%`) alongside `R_test = 68.8%`.
3. **Next Formulation Priority — Asymmetric OOD-Constrained `CWSR-QP`**:
   - The `18.8 pp` selectivity gap between `Slot 4+` (`68.8%`) and uniform-ridge `Slot 5` (`50.0%`, $\gamma I$) directly motivates **Asymmetric OOD-Constrained `CWSR-QP`**—preserving per-neuron OOD detectors ($\Gamma_{\text{OOD}}$) under explicit convex `Blind OOD` & `sCVaR` constraints inside the null-space projection $P_\perp$.

---

## Known Limitations & Cross-Runtime Parity

- **Single-Writer Set `R` (`n = 130`)**: Current `Repair Set R` establishes exact same-model controlled comparisons; Stage C plans both programmatic multi-writer `EMNIST/USPS` postal-grid scaling (`n = 500–1,000`, `>= 3` seeds) and unseen multi-writer human benchmarks (`>= 5–10` writers, `>= 300–500` samples).
- **Cross-Runtime Parity (`python3 tests/parity_test.py`)**: `120 / 120 (100.00%)` argmax agreement between browser TypeScript Float32 and Python reference inference (`max |Δlogit| <= 1e-4`).
