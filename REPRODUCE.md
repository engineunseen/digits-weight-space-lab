# Reproducibility Guide — UNSEEN ENGINE × ATDIGIT 64×64 Weight-Space Lab (v4.0.9)

This repository contains the complete reproducible benchmark comparing **Zero-SGD Weight-Space Repair** (`Gemini 4 Hydrogen`, `Interactive R1/R2+`, closed-form null-space `CWSR`) against frozen-base **Structural Growth (`+16`)** and **Full Gradient Fine-Tuning (`SGD/Adam`)** on a `77,611`-parameter `64×64` Depthwise-Separable Vision CNN (`11` classes: digits `0–9` + Class `10` `"Out of range"` OOD detector) evaluated on the strictly held-out **Repair Set R** (`n = 130`: `R_train = 82`, `R_test = 48`).

---

## 1. Quick Local Setup (GitHub Clone → Browser Stand)

All **7 CNN models run 100% client-side in browser Float32** with zero external ML runtime dependencies and **without needing any API key**. (A `GEMINI_API_KEY` in `.env` is strictly optional and only activates the out-of-competition "Ask Gemini" corner chat widget.)

```bash
git clone <YOUR_GITHUB_REPO_URL>
cd <REPO_DIR>
npm install
npm run build
npm run dev
```

Open **`http://127.0.0.1:3000`** in your browser.
- Every weight file loads from `public/weights/*.json` and is verified against `public/manifest.json` SHA-256 digests on load.
- For production serving after `npm run build`: `npm start` (runs `node server.ts` on port `3000`).

---

## 2. Official MNIST & Fashion-MNIST Datasets (SHA-256 Verified)

```bash
python3 data/download_mnist.py
```

Outputs:
- `data/raw/*.gz` (official MNIST + Fashion-MNIST IDX archives)
- `data/hashes.json` (source URLs, byte sizes, `.gz` and decompressed IDX SHA-256 hashes)

---

## 3. Train Model 1: Base CNN (`16→32→48→96→11`, `77,611` params)

Execution in Node.js 22+ via `tsx` (`seed = 42`). Supports epoch-by-epoch execution with exact optimizer resume state:

```bash
npx tsx train_v3/train_cnn_ref3.ts --start=1 --end=1 --skip-test
npx tsx train_v3/train_cnn_ref3.ts --start=2 --end=2 --skip-test
npx tsx train_v3/train_cnn_ref3.ts --start=3 --end=3 --skip-test
npx tsx train_v3/train_cnn_ref3.ts --start=4 --end=4
```

Outputs:
- `public/weights/v3_reference_cnn.json` (Slot 1 · Base CNN)
- `train_v3/checkpoint_v3_reference.json`

---

## 4. Two-Stage 7-Slot Repair Set R Benchmark (`data/repair_set_R.json`)

The canonical human-collected `130`-sample postal-index dataset lives in `data/repair_set_R.json` (`R_train = 82` variants 1–2; strictly held-out `R_test = 48` variants 3+ across Blocks `b1–b4`).

### Chronological Stage A (Slots 1–5 · Zero SGD · Zero `R_test` Leakage)
Slots 2–4 were sealed by SHA-256 **before** Slot 5 (`CWSR`) ran, and all of Stage A was sealed **before** Stage B ran:

```bash
# Slot 2: Autonomous Gemini 4 Hydrogen zero-SGD edit (ΔW = 78)
npx tsx experiment_v3/run_repair_r_slots.ts

# Slot 3: Interactive Round 1 (ΔW = 97, preserved untouched)
npx tsx experiment_v3/run_slot3_interactive_eval.ts

# Slot 4: Interactive Round 2+ [0-SGD Weight-Space Leader, ΔW = 117, 68.8% R_test]
npx tsx experiment_v3/run_slot4_interactive_plus_eval.ts

# Slot 5: Closed-Form Null-Space CWSR P_⊥ (2-fold CV on R_train + val5k, ΔW = 420, 52 ms)
npx tsx experiment_v3/run_slot5_cwsr_eval.ts
```

### Chronological Stage B (Slots 6–7 · Reference Ceilings)

```bash
# Slot 6: Frozen-Base +16 Structural Growth (h: 96→112, ΔW = 12,480)
# Slot 7: Full Network Fine-Tuning SGD/Adam [Overall Leader, ΔW = 68,971, 83.3% R_test]
npx tsx experiment_v3/run_stage_b_eval.ts
npx tsx experiment_v3/finish_stage_b_eval.ts
npx tsx experiment_v3/sync_manifest_v3.ts
```

---

## 5. Verified 7-Slot SHA-256 Registry (`public/manifest.json`)

| Slot | Model | File (`public/weights/`) | SHA-256 | `ΔW` | `R_test` (`n=48`) | `MNIST 10k` | `Blind OOD` |
|---:|---|---|---|---:|---:|---:|---:|
| 1 | Base CNN (`seed=42`) | `v3_reference_cnn.json` | `29ea83ccbd7f0f46820b3e77f9fd77fb0a9413f954f8abce62046f4ab1d9fc2a` | `0` | `10.4%` (`5/48`) | `96.71%` | `88.8%` |
| 2 | Gemini 4 Hydrogen (`0 SGD`) | `v3_r_llm_direct.json` | `bad3dec865599a7013ff507984d4fd9ae186b94ce5a682f76e783252e4b2772` | `78` | `56.3%` (`27/48`) | `97.39%` | `52.9%` |
| 3 | Interactive R1 (`0 SGD`) | `v3_r_llm_interactive.json` | `2ebf11aec2db949aae3f01513fda03059e155921a40b6269e13c668b7290beb7` | `97` | `60.4%` (`29/48`) | `96.29%` | `57.7%` |
| 4 | Interactive R2+ **[0-SGD Leader]** | `v3_r_llm_interactive_plus.json` | `f79baf98ba323aa588a270f412cb80a8ab5d7c4c5cdbe6ebe518543f1fbe9f3f` | `117` | `68.8%` (`33/48`) | `96.29%` | `65.8%` |
| 5 | Closed-Form `CWSR` (`0 SGD`) | `v3_r_cwsr.json` | `d3fe4d82725fa09579623b77a193947a18b2a556ab4df81134de38bff111b33c` | `420` | `50.0%` (`24/48`) | `95.87%` | `85.7%` |
| 6 | `+16` Growth (Frozen Base) | `v3_r_growth.json` | `e90f4f2cee58bdacb557a59c7fb4ce7b46dbacfdfe7c23f0c7e940401d84976f` | `12,480` | `75.0%` (`36/48`) | `96.93%` | `87.2%` |
| 7 | Full `SGD/Adam` **[Overall]** | `v3_r_sgd.json` | `e76ad2ffff10246fc0327eb95ec854152d8ff8f2025187d66679b435b55668b6` | `68,971` | `83.3%` (`40/48`) | `97.01%` | `81.6%` |

---

## 6. Verification Suites & Cross-Runtime Parity

```bash
# HTTP + manifest + SHA-256 + live dataset endpoint verification
npx tsx train_v3/verify_v3_http.ts http://127.0.0.1:3000

# Live 280×280 canvas stress suite on Base CNN
npx tsx train_v3/test_live_canvas.ts public/weights/v3_reference_cnn.json

# Python vs TypeScript Float32 preprocessing & logit parity (120/120 samples)
python3 tests/parity_test.py
```

---

## 7. Emerging Next Research Frontier (Proposed Priority & Stage C)

1. **Asymmetric OOD-Constrained `CWSR-QP` (Derived Next Method):**
   Comparing `Slot 4+` (`68.8%` `R_test`, `117` surgical edits protecting Class-10 OOD detectors `j15/j75/j87`) against `Slot 5` uniform-ridge `CWSR` (`50.0%` `R_test`, scalar $\gamma I$) exposed an `18.8 pp` selectivity gap inside the same frozen `96`-D feature subspace. This motivates **Asymmetric OOD-Constrained `CWSR-QP`** (documented in Paper Section 4, Eq. 2): replacing scalar ridge $\gamma I$ with per-neuron OOD preservation weighting $\Gamma_{\text{OOD}}$ and explicit convex inequality constraints capping `Blind OOD` / `sCVaR` tail regression inside the null-space projection $P_\perp$.
2. **Scalable Stage C Validation:**
   Before final journal submission (`TMLR` / `IEEE`), validate frozen Slots `1–7` (plus `CWSR-QP` as a new Stage B/C comparison) on: (a) a programmatic multi-writer postal-grid generator built atop `EMNIST/USPS` (`n = 500–1,000` samples across `>= 3` random seeds) and (b) `>= 5–10` independent human writers (`n >= 300` fresh samples) via the stand's built-in JSON batch evaluator without touching existing prompts or weights.
