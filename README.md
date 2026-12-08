# UNSEEN ENGINE · Weight-Space Vision Lab (`digits.unseenengine.tech`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24983008.svg)](https://doi.org/10.5281/zenodo.24983008)

**Zero-Gradient Weight-Space Repair in Convolutional Vision: From Interactive Human–LLM Synapse Surgery to Certifiable Asymmetric OOD-Constrained CWSR-QP**

- **Author:** Andrew Turtsevych (Andrii G. Turtsevych) · ORCID [`0009-0006-3537-2332`](https://orcid.org/0009-0006-3537-2332)
- **CERN Zenodo Preprint (DOI #2):** [`https://doi.org/10.5281/zenodo.24983008`](https://doi.org/10.5281/zenodo.24983008) · [`paper/Turtsevych_2026_Vision_WSR_Preprint.pdf`](paper/Turtsevych_2026_Vision_WSR_Preprint.pdf)
- **Live Interactive Verification Stand (v4.1.0, Zero-API-Key Client-Side Float32):** [`https://digits.unseenengine.tech`](https://digits.unseenengine.tech)
- **Prior Paper #1 (CWSR Foundation, DOI #1):** [`https://doi.org/10.5281/zenodo.24178680`](https://doi.org/10.5281/zenodo.24178680) · [`https://cwsr.unseenengine.tech`](https://cwsr.unseenengine.tech)

---

## Overview

This repository is the clean, reproducible public companion to the convolutional vision weight-space repair study on an auditable **77,611-parameter 64×64 Depthwise-Separable CNN** (`cnn-64-11-ref3`, seed = 42) with native Class-10 Out-of-Distribution (`Out of range`) detection.

Presenting angular postal-index digits inside dashed guide frames (**Repair Set R**, `n = 130`; `R_train = 82`, strictly held-out `R_test = 48`) drops the Base CNN from **96.71% MNIST** to **10.4% (5/48)**. Under a strict four-barrier zero-leakage protocol, **8 SHA-256-verified interventions** are benchmarked in strict `1–8` order (Slots 1–7 live on `digits.unseenengine.tech`, followed by distilled deterministic **Slot 8: Asymmetric OOD-Constrained CWSR-QP**).

## Verified 8-Slot Benchmark (`R_test = 48`, MNIST `10,000`, `Rot ±45° = 10,000`, Blind OOD `1,000`)

| Slot | Method | Modified Weights `‖ΔW‖₀` | `R_train` (82) | `R_test` (48) | MNIST 10k | Rot ±45° | Blind OOD (1k) | Time |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Base CNN (`seed=42`) | 0 | 11.0% (9/82) | 10.4% (5/48) | 96.71% | **92.2%** | **88.8%** | 745.1 s |
| 2 | Gemini 4 Hydrogen (`0 SGD`) | 78 | 43.9% (36/82) | 56.3% (27/48) | **97.39%** | 90.6% | 52.9% | 54.30 s |
| 3 | Interactive R1 (`0 SGD`) | 97 | 48.8% (40/82) | 60.4% (29/48) | 96.29% | 88.1% | 57.7% | 55.68 s |
| 4 | Interactive R2+ (`0 SGD` LLM Leader) | 117 | 76.8% (63/82) | **68.8%** (33/48) | 96.29% | 87.5% | 65.8% | 77.20 s |
| 5 | Closed-Form CWSR (`0 SGD`) | 420 | 41.5% (34/82) | 50.0% (24/48) | 95.87% | 88.9% | **85.7%** | **0.052 s** |
| 6 | +16 Growth (Frozen Base) | 12,480 | 100.0% (82/82) | 75.0% (36/48) | 96.93% | **92.0%** | 87.2% | 6.21 s |
| 7 | Full SGD/Adam (Overall) | 68,971 | 100.0% (82/82) | 83.3% (40/48) | 97.01% | 87.1% | 81.6% | 62.87 s |
| **8** | **Multi-Domain CWSR-QP (`0 LLM, 0 SGD`)** | **453** | **75.6%** (62/82) | **68.8%** (33/48, `+28/−0`) | **96.17%** | **88.2%** | **85.7%** | **3.90 s** |

## Quick Start (Local Stand & Independent Verification)

```bash
npm install --legacy-peer-deps
npm run dev          # launches local Float32 browser stand
npm run build        # builds static dist/ for Netlify
```

- **Verify 8/8 SHA-256 checksums + 520/520 Python-vs-TypeScript Float32 CNN parity (`max |Δlogit| ≤ 6e-6`):**
  ```bash
  python tests/verify_cnn_parity.py
  ```
- **Reproduce Slot 8 Multi-Domain Asymmetric CWSR-QP (`0 LLM, 0 SGD`, zero `R_test` access):**
  ```bash
  npx tsx experiment_v3/run_slot8b_multidomain_cwsr_qp.ts
  ```
- **Full cryptographic hashes & protocol:** see [`public/manifest.json`](public/manifest.json), [`REPRODUCE.md`](REPRODUCE.md), and [`MODEL_CARD.md`](MODEL_CARD.md).

## Citation

```bibtex
@misc{turtsevych2026visionwsr,
  author       = {Turtsevych, Andrii G.},
  title        = {Zero-Gradient Weight-Space Repair in Convolutional Vision: From Interactive Human--LLM Synapse Surgery to Certifiable Asymmetric OOD-Constrained CWSR-QP},
  howpublished = {CERN Zenodo Preprint},
  month        = dec,
  year         = {2026},
  doi          = {10.5281/zenodo.24983008},
  url          = {https://doi.org/10.5281/zenodo.24983008}
}
```
