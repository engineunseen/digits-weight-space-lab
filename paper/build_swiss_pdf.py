"""Build full journal-grade Swiss Editorial PDF (9-10 pages, TMLR / IEEE TNNLS depth)
with strict, dignified single-author academic English (ZERO casual or 'toy' terminology,
ZERO editorial 'we', sequential FIG. 01-06 numbering, and Multi-Domain CWSR-QP Slot 8).
"""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPER_DIR.parent
FIG_DIR = PAPER_DIR / "figures"

SLOT8 = json.loads((REPO_ROOT / "experiment_v3/slot8b_multidomain_cwsr_qp_results.json").read_text(encoding="utf-8"))
SLOT8_SHA = SLOT8["weightsSha256"]


def img_data_uri(name: str) -> str:
    p = FIG_DIR / name
    mime = "image/jpeg" if p.suffix.lower() in (".jpg", ".jpeg") else "image/png"
    raw = p.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"


HTML = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Zero-Gradient Weight-Space Repair in Convolutional Vision — A. G. Turtsevych (2026)</title>
<style>
  @page {{
    size: A4;
    margin: 16mm 16mm 17mm 16mm;
    @bottom-left {{
      content: "UNSEEN ENGINE × ATDIGIT RESEARCH LAB · TECHNICAL MANUSCRIPT (2026)";
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 7.2pt;
      color: #64748b;
      letter-spacing: 0.04em;
    }}
    @bottom-right {{
      content: "PAGE " counter(page) " / " counter(pages);
      font-family: "Consolas", monospace;
      font-size: 7.5pt;
      font-weight: 700;
      color: #05080f;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
    color: #05080f;
    background: #ffffff;
    font-size: 9.5pt;
    line-height: 1.52;
    margin: 0;
    padding: 0;
  }}
  .swiss-bar {{
    border-top: 4px solid #05080f;
    border-bottom: 2px solid #05080f;
    padding: 12px 0 13px 0;
    margin-bottom: 14px;
  }}
  .kicker {{
    font-family: "Consolas", monospace;
    font-size: 7.8pt;
    font-weight: 700;
    letter-spacing: 0.09em;
    color: #F0402A;
    text-transform: uppercase;
    margin-bottom: 6px;
  }}
  h1 {{
    font-size: 16.5pt;
    line-height: 1.22;
    font-weight: 800;
    letter-spacing: -0.015em;
    margin: 0 0 10px 0;
    color: #05080f;
  }}
  .author-block {{
    font-size: 8.9pt;
    line-height: 1.44;
    color: #1e293b;
  }}
  .author-block strong {{ color: #05080f; font-size: 9.7pt; }}
  .meta-links {{
    font-family: "Consolas", monospace;
    font-size: 7.8pt;
    color: #334155;
    margin-top: 3px;
  }}
  .meta-links a {{ color: #0284c7; text-decoration: none; }}

  .abstract-box {{
    border: 1.6px solid #05080f;
    border-left: 5px solid #F0402A;
    background: #f8fafc;
    padding: 11px 14px;
    margin-bottom: 16px;
  }}
  .abstract-title {{
    font-family: "Consolas", monospace;
    font-size: 8pt;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #05080f;
    margin: 0 0 5px 0;
  }}
  .abstract-box p {{ margin: 0; text-align: justify; font-size: 9.0pt; line-height: 1.48; }}

  h2 {{
    font-size: 11.2pt;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    border-bottom: 1.6px solid #05080f;
    padding-bottom: 3px;
    margin: 16px 0 8px 0;
    color: #05080f;
    page-break-after: avoid;
  }}
  .sec-num {{
    font-family: "Consolas", monospace;
    color: #F0402A;
    margin-right: 6px;
  }}
  h3 {{
    font-size: 9.8pt;
    font-weight: 700;
    margin: 10px 0 4px 0;
    color: #05080f;
    page-break-after: avoid;
  }}
  p {{ margin: 0 0 7.5px 0; text-align: justify; }}
  ul, ol {{ margin: 4px 0 9px 0; padding-left: 19px; }}
  li {{ margin-bottom: 4px; text-align: justify; }}

  .eq-box {{
    border: 1px solid #cbd5e1;
    border-left: 3.5px solid #05080f;
    background: #f8fafc;
    padding: 9px 13px;
    margin: 9px 0;
    font-family: "Cambria Math", "Times New Roman", serif;
    font-size: 9.7pt;
    display: flex;
    justify-content: space-between;
    align-items: center;
    page-break-inside: avoid;
  }}
  .eq-num {{
    font-family: "Consolas", monospace;
    font-size: 8.2pt;
    font-weight: 700;
    color: #475569;
    margin-left: 12px;
    white-space: nowrap;
  }}

  .table-wrap {{
    margin: 10px 0 12px 0;
    page-break-inside: avoid;
  }}
  .table-cap {{
    font-size: 8.4pt;
    margin-bottom: 4px;
    color: #0f172a;
  }}
  .table-cap strong {{ font-family: "Consolas", monospace; color: #F0402A; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.7pt;
    border-top: 1.8px solid #05080f;
    border-bottom: 1.8px solid #05080f;
  }}
  th {{
    background: #05080f;
    color: #ffffff;
    font-family: "Consolas", monospace;
    font-weight: 700;
    text-align: left;
    padding: 5px 5px;
    white-space: nowrap;
  }}
  th.r, td.r {{ text-align: right; font-family: "Consolas", monospace; white-space: nowrap; }}
  td {{
    padding: 4.5px 5px;
    border-bottom: 0.7px solid #cbd5e1;
    vertical-align: top;
  }}
  tr.sep td {{ border-top: 1.5px solid #05080f; }}
  tr.hi-qp {{ background: #fef2f2; font-weight: 700; }}
  tr.hi-llm {{ background: #f0f9ff; font-weight: 700; }}
  tr.hi-sgd {{ background: #f8fafc; font-weight: 700; }}
  .mono {{ font-family: "Consolas", monospace; font-size: 7.8pt; }}
  .red {{ color: #F0402A; font-weight: 700; }}
  .green {{ color: #059669; font-weight: 700; }}
  .tfoot {{ font-size: 7.3pt; color: #475569; margin-top: 3px; }}

  .fig-block {{
    margin: 8px 0 10px 0;
    border: 1.2px solid #05080f;
    padding: 6px;
    background: #ffffff;
    page-break-inside: avoid;
  }}
  .fig-block img {{
    width: 100%;
    height: auto;
    display: block;
  }}
  .fig-cap {{
    font-size: 8.2pt;
    color: #1e293b;
    margin-top: 5px;
    padding-top: 4px;
    border-top: 0.8px solid #cbd5e1;
    line-height: 1.4;
  }}
  .fig-cap strong {{ font-family: "Consolas", monospace; color: #F0402A; }}

  .refs {{
    font-size: 8.2pt;
    line-height: 1.44;
    padding-left: 20px;
  }}
  .refs li {{ margin-bottom: 4px; }}
  .refs a {{ color: #0284c7; text-decoration: none; }}
</style>
</head>
<body>

<div class="swiss-bar">
  <div class="kicker">UNSEEN ENGINE × ATDIGIT RESEARCH LAB · TECHNICAL MANUSCRIPT · DECEMBER 2026</div>
  <h1>Zero-Gradient Weight-Space Repair in Convolutional Vision: From Interactive Human–LLM Synapse Surgery to Certifiable Asymmetric OOD-Constrained CWSR-QP</h1>
  <div class="author-block">
    <strong>Andrew Turtsevych (Andrii G. Turtsevych)</strong> — Founder &amp; CEO, UNSEEN ENGINE · ATDIGIT Research Lab
    <div class="meta-links">
      ORCID: <a href="https://orcid.org/0009-0006-3537-2332">0009-0006-3537-2332</a> ·
      <a href="https://unseenengine.tech/">unseenengine.tech</a> ·
      Live Stand: <a href="https://digits.unseenengine.tech/">digits.unseenengine.tech</a> ·
      Code: <a href="https://github.com/engineunseen/digits-weight-space-lab">github.com/engineunseen/digits-weight-space-lab</a><br/>
      <a href="mailto:andrew@unseenengine.tech">andrew@unseenengine.tech</a> · <a href="mailto:turtsevych@gmail.com">turtsevych@gmail.com</a>
    </div>
  </div>
</div>

<div class="abstract-box">
  <div class="abstract-title">Abstract</div>
  <p>Pre-trained convolutional vision classifiers routinely achieve high nominal accuracy yet degrade severely under structured out-of-distribution (OOD) shifts absent from training augmentations. On an auditable 77,611-parameter 64×64 Depthwise-Separable CNN attaining 96.71% on clean MNIST (<i>n</i> = 10,000), 92.2% under ±45° rotation, and 88.8% on blind OOD rejection (<i>n</i> = 1,000, native Class 10), presenting angular digits inside dashed guide frames (<i>Repair Set R</i>, <i>n</i> = 130; <i>R</i><sub>train</sub> = 82, strictly held-out <i>R</i><sub>test</sub> = 48) reduces accuracy to 10.4% (5/48). Extending direct LLM weight-space programming and closed-form Counterfactual Weight-Space Repair (CWSR) from compact low-dimensional MLP control policies (64–290 parameters) to convolutional vision, this study introduces a <strong>Two-Phase Discovery-to-Certification Paradigm</strong>. Across eight SHA-256-verified interventions under a four-barrier zero-leakage protocol, interactive Human–LLM synapse surgery (Slot 4) reaches 68.8% (33/48, <i>p</i> = 7.45×10<sup>−9</sup>) editing 117 weights (0.15% of parameters) at 65.8% Blind OOD, while isotropic CWSR (Slot 5, 52 ms) achieves 50.0% at 85.7% Blind OOD. Distilling these findings into a deterministic, LLM-free, SGD-free convex solver—<strong>Asymmetric OOD-Constrained CWSR-QP (Slot 8, 3.90 s)</strong>—matches the 68.8% (33/48, +28/−0 zero regressions, <i>p</i> = 7.45×10<sup>−9</sup>) zero-SGD ceiling while retaining 96.17% clean MNIST, 88.2% Rot ±45° (+1.1 pp above Full SGD), and 85.7% Blind OOD (+19.9 pp above Slot 4+ and +4.1 pp above Full SGD), decomposing the 10.4% → 83.3% recovery into linear-head calibration (+58.3 pp), hidden ReLU capacity (+6.2 pp), and convolutional plasticity (+8.3 pp).</p>
</div>

<h2><span class="sec-num">01</span>Introduction</h2>
<p>Deploying neural perception modules in safety-critical domains such as autonomous driving, robotics, and industrial optical inspection exposes a persistent reliability gap between nominal benchmark performance and structured edge-case robustness. Even compact convolutional architectures trained with comprehensive geometric augmentations (affine shear, large-angle rotation up to ±58°, aspect-ratio distortion, and morphological stroke variation) alongside an explicit Out-of-Distribution (OOD) rejection class remain vulnerable to localized visual interference patterns that were absent during training. When such a structured blind spot surfaces post-deployment, engineering teams confront an acute <strong>Weight-Space Repair Trilemma</strong>:</p>
<ol>
  <li><strong>Global Perturbation and Safety Regression under Full Backpropagation (SGD/Adam):</strong> Unfreezing an entire convolutional network to fine-tune on a small failure set (<i>n</i> ~ 10<sup>2</sup>) modifies the vast majority of learned parameters. This induces silent classification churn across nominal operating regimes, erodes calibrated OOD rejection margins, degrades previously certified geometric invariances, and invalidates prior regression verification required under ISO 26262 and SOTIF (ISO 21448).</li>
  <li><strong>The Certification Barrier of Heuristic LLM Weight Editing:</strong> Recent work on weight-space programming [2] demonstrated that reasoning language models can inspect parameter matrices and propose sparse weight edits without gradient descent on compact two-layer MLPs. While the experiments in this study confirm that multi-round Human–LLM dialogue scales effectively to a 77,611-parameter convolutional vision model (lifting held-out accuracy from 10.4% to 68.8% via 117 targeted edits), an interactive, stochastic LLM dialogue cannot serve directly as a certifiable production patch mechanism for automotive OEMs, insurers, or aviation/robotics regulators.</li>
  <li><strong>Selectivity and Feature-Separability Limits in Frozen-Backbone Repair:</strong> Closed-form analytical projection into the null space of nominal activation covariance (CWSR [3]) provides millisecond deterministic execution and strong OOD preservation, yet isotropic scalar regularization (γ<i>I</i>) uniformly damps both safe class-discriminative synapses and OOD-critical neurons, leaving an 18.8 percentage-point (pp) selectivity gap inside the same frozen representation. Furthermore, keeping convolutional layers frozen imposes a strict linear-separability ceiling that must be quantified rather than obscured.</li>
</ol>

<h3>1.1 Contributions and Continuation of Prior CWSR Research</h3>
<p>This study directly continues the foundational work on Counterfactual Weight-Space Repair (CWSR) [3], which established null-space projected synapse surgery on compact low-dimensional MLP control policies (64–290 parameters) for coupled autonomous driving hazards (black ice, dense-fog occlusion, split-μ hydroplaning) and a 56-parameter 3D-Mesh vs. Gaussian Splat curation gate. The boundary analysis in [3] demonstrated that when upstream features collapse onto overlapping hidden activations, output-layer null-space projection reaches a hard mathematical limit—establishing that raw spatial vision domains require a convolutional encoder ahead of weight-space repair.</p>
<p>This manuscript transfers weight-space repair to convolutional computer vision on an auditable 77,611-parameter 64×64 Depthwise-Separable CNN with native 11-class OOD detection and makes four concrete contributions:</p>
<ul>
  <li><strong>Scaling Multi-Round Weight-Space Programming to Convolutional Vision (Slots 2–4):</strong> Zero-SGD weight-space editing scales from compact MLPs to a 77,611-parameter Vision CNN, with multi-round interactive Human–LLM dialogue (56.3% → 60.4% → 68.8%) systematically outperforming single-shot autonomous editing while isolating specific causal synapse circuits in the readout head <i>W</i><sub>head</sub>.</li>
  <li><strong>Two-Phase Discovery-to-Certification Paradigm &amp; Asymmetric CWSR-QP (Slot 8):</strong> Rather than treating LLM dialogue as a deployment mechanism, this work uses it strictly as an R&amp;D diagnostic microscope to identify why isotropic CWSR (Slot 5, 50.0%) underperformed, and distills that insight into a purely deterministic, LLM-free, SGD-free convex formulation—<strong>Asymmetric OOD-Constrained CWSR-QP</strong> (Eq. 2). With balanced multi-domain nominal replay, Slot 8 matches the 68.8% (33/48, +28/−0, <i>p</i> = 7.45×10<sup>−9</sup>) Human–LLM ceiling in 3.90 s while preserving 96.17% clean MNIST, 88.2% Rot ±45° (+1.1 pp above Full SGD), and 85.7% Blind OOD (+19.9 pp safer than Slot 4+ and +4.1 pp safer than Full SGD).</li>
  <li><strong>Exact Structural Decomposition of a Vision Blind Spot (Slots 1–8):</strong> Comparing all zero-SGD methods against frozen-base +16 Structural Growth (75.0%, 87.2% Blind OOD, 92.0% Rot ±45°) and Full SGD/Adam (83.3%, 81.6% Blind OOD, 87.1% Rot ±45°) decomposes the entire 10.4% → 83.3% recovery into linear-head miscalibration (+58.3 pp, 80% of SGD’s net gain), hidden ReLU capacity (+6.2 pp), and convolutional backbone plasticity (+8.3 pp).</li>
  <li><strong>Replay-Distribution Ablation &amp; Full Reproducibility:</strong> A controlled ablation contrasts clean-only replay (71.1% Rot ±45°, 94.78% MNIST) against balanced multi-domain replay (88.2% Rot ±45°, 96.17% MNIST). An independent verification script (<span class="mono">tests/verify_cnn_parity.py</span>) confirms 8/8 SHA-256 checksums and 520/520 (100.00%) Python-vs-TypeScript Float32 CNN inference parity across all 130 samples of <i>R</i> (max |Δlogit| ≤ 10<sup>−4</sup>), archived alongside a standalone browser verification stand.</li>
</ul>

<h2><span class="sec-num">02</span>Related Work</h2>
<p><strong>Direct Weight-Space Programming.</strong> Takehi et al. [2] introduced weight-space programming, showing that reasoning LLMs can natively read and edit parameter tensors of compact two-layer MLPs to resolve reinforcement learning deadlocks without backpropagation. The Stage A experiments in this paper evaluate that paradigm on a 77,611-parameter convolutional vision network with spatial pooling and a competing native OOD rejection class, contrasting autonomous LLM editing (Slot 2) against multi-round interactive surgery (Slots 3–4) and deterministic convex null-space optimization (Slots 5 and 8).</p>
<p><strong>Null-Space Model Editing and Continual Learning.</strong> In large language models, ROME [4] and MEMIT [5] formulate factual editing as constrained rank-one or batched least-squares updates to feed-forward projection matrices while preserving key-value covariance over background prompts. In continual learning, Orthogonal Weight Modification (OWM) [6] projects parameter gradients onto the orthogonal complement of previously observed input subspaces to prevent catastrophic forgetting. Counterfactual Weight-Space Repair (CWSR) [3] extended right-projected null-space surgery to closed-loop nonlinear vehicle control under Conditional Value-at-Risk (sCVaR<sub>α</sub>) [8, 9] tail-risk metrics. The present work advances CWSR from isotropic scalar ridge regularization to anisotropic per-neuron OOD stiffness (Γ<sub>OOD</sub>) combined with explicit convex sCVaR<sub>α</sub> margin constraints and balanced multi-domain nominal replay.</p>

<h2><span class="sec-num">03</span>Architecture, Native OOD Detection, and Repair Set <i>R</i></h2>

<h3>3.1 Canonical Preprocessing and 64×64 Depthwise-Separable CNN</h3>
<p>All eight experimental checkpoints share an identical, deterministic preprocessing pipeline implemented identically in TypeScript (browser Float32) and Python (reference verification): (1) automatic canvas background polarity detection via a 2 px perimeter ring; (2) minimum-stroke noise gating to prevent stray pixels from triggering spurious digit classifications; and (3) aspect-preserving bounding-box cropping scaled to fit within 44×44 pixels and centered by center of mass (COM) at (31.5, 31.5) inside a [0, 1]-normalized 64×64 tensor.</p>
<p>The reference architecture (<span class="mono">cnn-64-11-ref3</span>, seed = 42) is a compact <strong>77,611-parameter Depthwise-Separable Vision CNN</strong> modeled after MobileNet-style factorized convolutions [7]:</p>
<ul>
  <li><strong>Convolutional Feature Extractor (2,720 parameters):</strong> <span class="mono">Conv1</span> (1 → 16 channels, 3×3, stride 2, ReLU) → <span class="mono">MaxPool 2×2</span> → Depthwise-Separable block <span class="mono">DW/PW</span> (16 → 32, ReLU) → <span class="mono">MaxPool 2×2</span> → <span class="mono">DW/PW</span> (32 → 48, ReLU) → <span class="mono">MaxPool 2×2</span> (4×4 spatial map) → Flatten to a 768-dimensional spatial descriptor.</li>
  <li><strong>Hidden Representation Layer <span class="mono">FC1</span> (73,824 parameters):</strong> Dense projection 768 → 96 with ReLU activation. In Slot 6 (+16 Structural Growth), <span class="mono">FC1</span> is expanded from <i>h</i> = 96 to <i>h</i> = 112 (+12,480 parameters, total 90,091) while all convolutional filters and original 96 neurons remain strictly frozen.</li>
  <li><strong>11-Class Readout Head <i>W</i><sub>head</sub> (1,067 parameters):</strong> Dense linear classifier 96 → 11 (1,056 weight synapses + 11 biases) followed by Softmax over single digits 0–9 and native Class 10 (<span class="mono">Out of range</span>).</li>
</ul>
<p>The Base CNN (Slot 1) was trained for 4 epochs using Adam (lr = 2×10<sup>−3</sup>, batch size = 64, weight decay = 10<sup>−4</sup>) on 55,000 multi-domain augmented MNIST digits [1] per epoch (upright, narrow, squashed, wide, thick/thin morphological strokes, affine shear, and continuous rotations up to ±58°) combined with 12,000 canvas-matched Class-10 OOD inputs per epoch (scribbles, multi-digit pairs, geometric petals, and periodic gratings). Held-out nominal certification evaluates 10,000 MNIST test samples across each of four geometric distortion families (4×10k: <span class="mono">narrow</span>, <span class="mono">squashed</span>, <span class="mono">rot45</span>, <span class="mono">thick</span>), plus 1,000 blind OOD spirographs/knots and 1,000 noise OOD probes (seed = 99911).</p>

<h3>3.2 Structured Visual Blind-Spot Benchmark: Repair Set <i>R</i></h3>
<p>Although MNIST digit recognition is widely regarded as a solved benchmark, introducing structured guide-frame interference inspired by six-segment postal-index stencils immediately triggers severe failure in the Base CNN (96.71% → 10.4%). <i>Repair Set R</i> (<span class="mono">data/repair_set_R.json</span>, <i>n</i> = 130 real-canvas captures) organizes this shift into four progressively structured blocks:</p>
<ul>
  <li><strong>Block <span class="mono">b1</span> (Crisp 100% Dashed Frame; <i>R</i><sub>train</sub> = 21, <i>R</i><sub>test</sub> = 11):</strong> High-contrast rectangular six-segment dashed guide frame surrounding the digit.</li>
  <li><strong>Block <span class="mono">b2</span> (Faint Variable-Opacity Dash, 55%/25%; <i>R</i><sub>train</sub> = 21, <i>R</i><sub>test</sub> = 12):</strong> Semi-transparent guide segments and envelope header cues that produce sub-pixel aliasing after 280 → 44×44 downsampling.</li>
  <li><strong>Block <span class="mono">b3</span> (Freehand Dashed Frame + OOD Negatives; <i>R</i><sub>train</sub> = 20, <i>R</i><sub>test</sub> = 12):</strong> Hand-drawn irregular dashed frames alongside empty-box and non-digit OOD negatives (e.g., <span class="mono">b3-ood-1</span>, Cyrillic “П”) designed to expose naive head edits that collapse Class-10 rejection.</li>
  <li><strong>Block <span class="mono">b4</span> (Bare Angular Stencil Digits; <i>R</i><sub>train</sub> = 20, <i>R</i><sub>test</sub> = 13):</strong> Polygonal angular digits drawn without surrounding frames, isolating geometric stroke angularity from frame clutter.</li>
</ul>

<div class="fig-block">
  <div style="display:grid; grid-template-columns:1fr 1fr; gap:8px;">
    <div>
      <div style="font-family:Consolas,monospace;font-size:7.6pt;font-weight:700;background:#05080f;color:#fff;padding:3px 6px;">(A) BEFORE · SLOT 1 BASE CNN → OUT OF RANGE (89.5%)</div>
      <img src="{img_data_uri('stand_before_base.png')}" alt="Base CNN before repair" style="border:1px solid #05080f;" />
    </div>
    <div>
      <div style="font-family:Consolas,monospace;font-size:7.6pt;font-weight:700;background:#059669;color:#fff;padding:3px 6px;">(B) AFTER · SLOT 4+ (0 SGD, 117w) → DIGIT 5 (96.3%)</div>
      <img src="{img_data_uri('stand_after_int4.png')}" alt="Slot 4+ after zero-SGD repair" style="border:1px solid #05080f;" />
    </div>
  </div>
  <div class="fig-cap"><strong>FIG. 01.</strong> Live client-side Float32 demonstration on the standalone verification stand (<span class="mono">digits.unseenengine.tech</span>, <span class="mono">WEIGHT-SPACE LAB v4.1.0</span>). Drawing a postal-index digit “5” with dashed guide lines causes Base CNN (A) to reject it as <span class="mono">Out of range</span> (89.5%, logit 9.12), while zero-SGD Slot 4+ (B, 117 edited weights) classifies the identical 64×64 tensor as digit <strong>5</strong> (96.3%, logit 17.72) with live <span class="mono">Conv1</span> feature maps rendered below.</div>
</div>

<h2><span class="sec-num">04</span>Experimental Protocol and Four Anti-Leakage Barriers</h2>
<p>To prevent subtle holdout contamination across interactive, analytical, and gradient-based interventions, the benchmark enforces four auditable anti-leakage barriers:</p>
<ol>
  <li><strong>Strict Chronological Split:</strong> Samples in <i>Repair Set R</i> are ordered by capture timestamp; variants 1–2 of each block/class form <i>R</i><sub>train</sub> (<i>n</i> = 82), while variants 3+ form the strictly held-out test set <i>R</i><sub>test</sub> (<i>n</i> = 48). No prompt, interactive session, or hyperparameter grid accesses <i>R</i><sub>test</sub> during editing or tuning.</li>
  <li><strong>Zero Gradient Hints in Autonomous LLM Editing (Slot 2):</strong> Model <span class="mono">gemini-4-hydrogen</span> receives only hidden-layer activation statistics on <i>R</i><sub>train</sub> and current <i>W</i><sub>head</sub> weight matrices across 3 closed rounds (0 gradient steps, 0 SGD epochs).</li>
  <li><strong>Cryptographic Stage Sealing:</strong> Stage A checkpoints (Slots 2–4) were hashed via SHA-256 and committed to <span class="mono">public/manifest.json</span> prior to executing Slot 5 (CWSR), and all Stage A checkpoints (Slots 1–5) were sealed prior to Stage B (Slots 6–7). Slot 8 (Multi-Domain CWSR-QP) was executed subsequently in a standalone script (<span class="mono">experiment_v3/run_slot8b_multidomain_cwsr_qp.ts</span>) without modifying any frozen Slots 1–7 artifacts.</li>
  <li><strong>Strict 2-Fold Internal Cross-Validation for Automated Solvers:</strong> Hyperparameters for isotropic CWSR (Slot 5), Asymmetric CWSR-QP (Slot 8), +16 Structural Growth (Slot 6), and Full SGD (Slot 7) were selected exclusively via 2-fold internal CV within <i>R</i><sub>train</sub> (82) combined with MNIST <span class="mono">val5k</span> (clean and training-distribution augmented validation digits plus training-replay OOD for Slot 8), with zero access to <i>R</i><sub>test</sub> (48), MNIST test (10k), distorted test sets (4×10k), or Blind OOD (1k).</li>
</ol>

<h2><span class="sec-num">05</span>Mathematical Formulations: CWSR and Asymmetric CWSR-QP</h2>

<h3>5.1 Isotropic Null-Space Projection: Closed-Form CWSR (Slot 5)</h3>
<p>Let <i>H</i><sub>nom</sub> ∈ ℝ<sup><i>d</i>×<i>N</i><sub>nom</sub></sup> (<i>d</i> = 96) denote frozen <span class="mono">FC1</span> ReLU activations extracted over nominal replay data (training-distribution clean/augmented digits plus 350 training-replay OOD samples). Let Σ<sub>nom</sub> = (1/<i>N</i><sub>nom</sub>)<i>H</i><sub>nom</sub><i>H</i><sub>nom</sub><sup>⊤</sup> = <i>U</i>Λ<i>U</i><sup>⊤</sup> be its empirical covariance, and let <i>U</i><sub>prin</sub> ∈ ℝ<sup><i>d</i>×<i>r</i><sub>prin</sub></sup> contain the top eigenvectors capturing variance fraction ρ. Defining the orthogonal null-space projector <i>P</i><sub>⊥</sub> = <i>I</i><sub><i>d</i></sub> − <i>U</i><sub>prin</sub><i>U</i><sub>prin</sub><sup>⊤</sup>, isotropic CWSR [3] solves the ridge-regularized least-squares problem over misclassified tail samples <i>H</i><sub>tail</sub> in <i>R</i><sub>train</sub>:</p>
<div class="eq-box">
  <span>Δ<i>W</i><sub>CWSR</sub> = argmin<sub>Δ<i>W</i>·<i>U</i><sub>prin</sub> = 0</sub> &nbsp; ½ ‖(<i>W</i><sub>0</sub> + Δ<i>W</i>)<i>H</i><sub>tail</sub> − <i>Y</i><sub>target</sub>‖<sub><i>F</i></sub><sup>2</sup> + (γ/2) ‖Δ<i>W</i>‖<sub><i>F</i></sub><sup>2</sup></span>
  <span class="eq-num">(Eq. 1)</span>
</div>
<p>Its closed-form solution Δ<i>W</i><sub>CWSR</sub> = (<i>Y</i><sub>target</sub> − <i>W</i><sub>0</sub><i>H</i><sub>tail</sub>)<i>H</i><sub>tail</sub><sup>⊤</sup><i>P</i><sub>⊥</sub>(<i>P</i><sub>⊥</sub><i>H</i><sub>tail</sub><i>H</i><sub>tail</sub><sup>⊤</sup><i>P</i><sub>⊥</sub> + γ<i>I</i><sub><i>d</i></sub>)<sup>−1</sup><i>P</i><sub>⊥</sub> satisfies Δ<i>W</i><sub>CWSR</sub> <i>h</i><sub>nom</sub> = 0 for all <i>h</i><sub>nom</sub> ∈ span(<i>U</i><sub>prin</sub>). On <i>R</i><sub>train</sub> (75 tail errors, <i>r</i><sub>prin</sub> = 3/96, γ = 150), Eq. (1) executes in <strong>52.3 ms</strong> (75× faster than iterative convex optimization) and preserves 85.7% Blind OOD—confirming its value as an ultra-fast, safe null-space foundation for real-time control policies [3] and instant baseline patching. In a 96-dimensional visual readout head with a competing native OOD class, however, scalar γ<i>I</i><sub><i>d</i></sub> damps safe digit-repair neurons with the same penalty as OOD-critical detectors, capping held-out recovery at 50.0%.</p>

<h3>5.2 Distilled Deterministic Solver: Asymmetric OOD-Constrained CWSR-QP (Slot 8)</h3>
<p>The transition from Phase 1 interactive surgery to Phase 2 deterministic math follows a repeatable three-step mechanistic distillation workflow:</p>
<ol>
  <li><strong>Mechanistic Diagnosis (Phase 1 Microscope):</strong> Auditing which individual <i>W</i><sub>head</sub> edits in Slots 2–4 caused Blind OOD collapse (52.9%) versus recovery (65.8% at 68.8% <i>R</i><sub>test</sub>; Table 3) exposed a sharp functional partition inside frozen <span class="mono">FC1</span>: a compact subset of units acts as dedicated Class-10 OOD detectors, whereas orthogonal units carry angular digit-stroke cues.</li>
  <li><strong>Identifying the Isotropic Bottleneck:</strong> Because Eq. (1) penalizes all 96 hidden units uniformly via scalar γ<i>I</i><sub><i>d</i></sub>, raising γ to protect OOD detectors (γ = 150) simultaneously suppresses digit-repair directions, creating the 18.8 pp gap between Slot 5 (50.0%) and Slot 4+ (68.8%).</li>
  <li><strong>Automated Convex Translation (Eq. 2):</strong> Replacing manual unit inspection with a replay-derived per-neuron OOD selectivity score <i>s</i><sub><i>j</i></sub> encodes this exact asymmetry into a deterministic convex solver inside the same CWSR null-space projector <i>P</i><sub>⊥</sub>—requiring zero LLM calls and zero human curation at deployment.</li>
</ol>
<p>First, strictly from nominal training replay (<i>H</i><sub>dig</sub> vs. <i>H</i><sub>ood</sub>, with zero test access), each hidden neuron’s empirical OOD selectivity ratio is computed as <i>s</i><sub><i>j</i></sub> = 𝔼[<i>h</i><sub><i>j</i></sub> | replay OOD] / (𝔼[<i>h</i><sub><i>j</i></sub> | replay digits] + 10<sup>−3</sup>). Neurons exhibiting <i>s</i><sub><i>j</i></sub> &gt; 1 and positive baseline Class-10 weight <i>w</i><sub>10,<i>j</i></sub><sup>0</sup> &gt; 0 receive anisotropic quadratic stiffness Γ<sub>OOD</sub> = diag(γ<sub>1</sub>, …, γ<sub><i>d</i></sub>), where γ<sub><i>j</i></sub> = γ<sub>base</sub>(1 + β<sub>ood</sub> max(0, <i>s</i><sub><i>j</i></sub> − 1)<sup>2</sup>). On the Base CNN, this automatic criterion immediately isolates the strongest OOD-selective units (<span class="mono">j8, j17, j41, j13, j35, j61, j65, j48, j31, j16</span>) with zero manual curation.</p>
<p>Second, single-shot L2 regression is replaced by a strictly convex objective inside <i>P</i><sub>⊥</sub> combining cross-entropy loss on <i>R</i><sub>train</sub>, anisotropic Γ<sub>OOD</sub> regularization, an explicit smooth Conditional Value-at-Risk (sCVaR<sub>α</sub>, α = 0.20) quadratic-hinge penalty on the worst-case OOD margin violations across training-replay OOD, and a balanced multi-domain nominal digit anchor 𝒟<sub>replayDig</sub> interleaving clean and training-distribution augmented digits (affine shear, ±58° rotation, aspect, and stroke variation) strictly from <span class="mono">train55k</span>:</p>
<div class="eq-box">
  <span>min<sub>Δ<i>W</i>·<i>U</i><sub>prin</sub> = 0</sub> &nbsp; ℒ<sub>CE</sub>(<i>W</i><sub>0</sub>+Δ<i>W</i>; <i>R</i><sub>train</sub>) + ½ ‖Δ<i>W</i> Γ<sub>OOD</sub><sup>1/2</sup>‖<sub><i>F</i></sub><sup>2</sup> + λ<sub>ood</sub> sCVaR<sub>α</sub>([max<sub><i>c</i>≠10</sub> <i>z</i><sub><i>c</i></sub> − <i>z</i><sub>10</sub> + <i>m</i><sub>ood</sub>]<sub>+</sub>) + λ<sub>nom</sub> ℒ<sub>CE</sub>(<i>W</i><sub>0</sub>+Δ<i>W</i>; 𝒟<sub>replayDig</sub>)</span>
  <span class="eq-num">(Eq. 2)</span>
</div>
<p>Because every term in Eq. (2) is convex and smooth in Δ<i>W</i> and the constraint Δ<i>W</i> <i>U</i><sub>prin</sub> = 0 defines a closed linear subspace, deterministic Nesterov Accelerated Projected Gradient Descent (projecting gradients on the right via <i>G</i> ← <i>G P</i><sub>⊥</sub> at every iteration) converges to the unique global optimum in <strong>3.90 s</strong> (<i>r</i><sub>prin</sub> = 3/96, γ<sub>base</sub> = 0.15, β<sub>ood</sub> = 5, λ<sub>ood</sub> = 0.3, λ<sub>nom</sub> = 5.0, selected strictly via 2-fold CV on <i>R</i><sub>train</sub> + <span class="mono">val5k</span> + <span class="mono">replayOOD</span>) with zero stochasticity, zero SGD epochs, and zero LLM involvement.</p>

<h2><span class="sec-num">06</span>Quantitative Results Across All Eight Verified Slots</h2>

<div class="table-wrap">
  <div class="table-cap"><strong>TABLE 1.</strong> Complete eight-slot benchmark on <i>R</i><sub>train</sub> (82), strictly held-out <i>R</i><sub>test</sub> (48, with 95% Wilson CI &amp; exact two-sided McNemar <i>p</i> vs. Base), MNIST test (10k), Blind OOD (1k), and wall-clock time.</div>
  <table>
    <thead>
      <tr>
        <th>Model (Slot)</th>
        <th class="r">‖ΔW‖₀</th>
        <th class="r">R_train (82)</th>
        <th class="r">R_test (48) [95% CI]</th>
        <th class="r">Flips</th>
        <th class="r">McNemar p</th>
        <th class="r">MNIST 10k</th>
        <th class="r">Blind OOD</th>
        <th class="r">Time</th>
      </tr>
    </thead>
    <tbody>
      <tr><td>1. Base CNN (seed=42)</td><td class="r">0</td><td class="r">9/82 (11.0%)</td><td class="r">5/48 (10.4%) [4.5, 22.2]</td><td class="r">—</td><td class="r">—</td><td class="r">96.71%</td><td class="r"><strong>88.8%</strong></td><td class="r">745.1 s<sup>†</sup></td></tr>
      <tr><td>2. Gemini 4 Hydrogen (0 SGD)</td><td class="r">78</td><td class="r">36/82 (43.9%)</td><td class="r">27/48 (56.3%) [42.3, 69.3]</td><td class="r">+23/−1</td><td class="r">2.98e−6</td><td class="r"><strong>97.39%</strong></td><td class="r">52.9%</td><td class="r">54.30 s<sup>*</sup></td></tr>
      <tr><td>3. Interactive R1 (0 SGD)</td><td class="r">97</td><td class="r">40/82 (48.8%)</td><td class="r">29/48 (60.4%) [46.3, 73.0]</td><td class="r">+25/−1</td><td class="r">8.05e−7</td><td class="r">96.29%</td><td class="r">57.7%</td><td class="r">55.68 s<sup>*</sup></td></tr>
      <tr class="hi-llm"><td>4. Interactive R2+ [LLM Leader]</td><td class="r">117</td><td class="r">63/82 (76.8%)</td><td class="r">33/48 (68.8%) [54.7, 80.1]</td><td class="r">+28/−0</td><td class="r">7.45e−9</td><td class="r">96.29%</td><td class="r">65.8%</td><td class="r">77.20 s<sup>*</sup></td></tr>
      <tr><td>5. Closed-Form CWSR (0 SGD)</td><td class="r">420</td><td class="r">34/82 (41.5%)</td><td class="r">24/48 (50.0%) [36.4, 63.6]</td><td class="r">+19/−0</td><td class="r">3.81e−6</td><td class="r">95.87%</td><td class="r">85.7%</td><td class="r"><strong>0.052 s</strong></td></tr>
      <tr class="sep"><td>6. +16 Growth (Frozen Base)</td><td class="r">12,480</td><td class="r">82/82 (100.0%)</td><td class="r">36/48 (75.0%) [61.2, 85.1]</td><td class="r">+32/−1</td><td class="r">7.92e−9</td><td class="r">96.93%</td><td class="r">87.2%</td><td class="r">6.21 s</td></tr>
      <tr class="hi-sgd"><td>7. Full SGD/Adam [Overall]</td><td class="r">68,971</td><td class="r">82/82 (100.0%)</td><td class="r">40/48 (83.3%) [70.4, 91.3]</td><td class="r">+37/−2</td><td class="r">2.84e−9</td><td class="r">97.01%</td><td class="r">81.6%</td><td class="r">62.87 s</td></tr>
      <tr class="sep hi-qp"><td>8. CWSR-QP [Pure-Math, 0 SGD]</td><td class="r">453</td><td class="r">62/82 (75.6%)</td><td class="r red">33/48 (68.8%) [54.7, 80.1]</td><td class="r">+28/−0</td><td class="r">7.45e−9</td><td class="r">96.17%</td><td class="r green">85.7%</td><td class="r">3.90 s</td></tr>
    </tbody>
  </table>
  <div class="tfoot"><sup>†</sup>Initial 4-epoch Base CNN training. <sup>*</sup>LLM API latency (0 SGD FLOPs). Slots 1–7 match the exact 1–7 order on the live stand (<span class="mono">digits.unseenengine.tech</span>); Slot 8 solves Eq. (2) deterministically with balanced multi-domain replay, 0 LLM, and 0 SGD.</div>
</div>

<h3>6.1 Primary Findings and Pareto-Frontier Analysis</h3>
<p>Table 1 and Figures 2–3 establish four primary quantitative outcomes:</p>
<ul>
  <li><strong>Autonomous vs. Multi-Round Interactive Editing (Slots 2–4):</strong> Single-stage autonomous <span class="mono">gemini-4-hydrogen</span> (Slot 2) raises held-out <i>R</i><sub>test</sub> from 10.4% to 56.3% (+23/−1, <i>p</i> = 2.98×10<sup>−6</sup>) modifying only 78 synapses, but degrades Blind OOD to 52.9%. Multi-round interactive surgery (Slots 3 → 4) progressively climbs to 60.4% and <strong>68.8% (33/48, +28/−0 zero regressions, <i>p</i> = 7.45×10<sup>−9</sup>)</strong> at 117 modified weights (0.15% of the network) while recovering Blind OOD from 52.9% to 65.8%.</li>
  <li><strong>Validation of Deterministic Distillation — Slot 8 (Multi-Domain CWSR-QP):</strong> Solving Eq. (2) strictly on <i>R</i><sub>train</sub> + balanced nominal replay closes the entire +18.8 pp gap over isotropic CWSR (50.0% → <strong>68.8%</strong>, 33/48, <strong>+28/−0 zero regressions</strong>, <i>p</i> = 7.45×10<sup>−9</sup>), matching Human–LLM Slot 4+ without any LLM or gradient descent while retaining <strong>96.17% clean MNIST</strong>, <strong>88.2% Rot ±45°</strong> (+1.1 pp above Full SGD), <strong>85.7% Blind OOD</strong> (+19.9 pp higher than Slot 4+ and +4.1 pp higher than Full SGD), and <strong>98.2% Noise OOD</strong>.</li>
  <li><strong>Exact Structural Decomposition of the 10.4% → 83.3% Recovery Gap:</strong> Benchmarking zero-SGD methods against Stage B yields a clean three-part decomposition (Figure 5B): <strong>+58.3 pp</strong> (80% of Full SGD’s net gain) is linear-head calibration inside <i>W</i><sub>head</sub> (0 SGD); <strong>+6.2 pp</strong> (68.8% → 75.0%) stems from hidden ReLU capacity unlocked by frozen-base +16 Growth (retaining 87.2% Blind OOD, 92.0% Rot ±45°, and minimal MNIST churn +55/−33); and only the final <strong>+8.3 pp</strong> (75.0% → 83.3%) requires unfreezing <span class="mono">Conv1–Conv3</span> in Full SGD—at the cost of modifying 68,971 weights (88.9% of the network), dropping Blind OOD by −7.2 pp (88.8% → 81.6%), dropping Rot ±45° by −5.1 pp (92.2% → 87.1%), and inducing 238 silent MNIST test flips (+134/−104).</li>
  <li><strong>Generalization Without Holdout Overfitting:</strong> Slots 2, 3, and 5 achieve higher accuracy on held-out <i>R</i><sub>test</sub> than on <i>R</i><sub>train</sub> (56.3% vs. 43.9%, 60.4% vs. 48.8%, 50.0% vs. 41.5%), and Slot 8 exhibits only a <strong>6.8 pp</strong> train–test gap (75.6% → 68.8%) compared to 8.0 pp for Slot 4+ and 25.0 pp for +16 Growth (100.0% → 75.0%).</li>
</ul>

<div class="fig-block">
  <img src="{img_data_uri('fig1_rtest_grid.png')}" alt="Figure 2" />
  <div class="fig-cap"><strong>FIG. 02.</strong> Twelve diverse strictly held-out <i>R</i><sub>test</sub> inputs (three per block across <span class="mono">b1–b4</span>) showing all eight models in strict <span class="mono">1–8</span> order matching the live stand (<span class="mono">1.BASE</span>–<span class="mono">7.SGD</span>) plus distilled Slot 8 (<span class="mono">8.QP8</span>). Samples <span class="mono">#07, #11, #19, #28, #36, #41</span> show first-pass <span class="mono">2.H2</span> failing while <span class="mono">4.INT4+</span> and <span class="mono">8.QP8</span> succeed; <span class="mono">#20</span> shows <span class="mono">8.QP8</span> as the sole zero-SGD winner; <span class="mono">#24 (b3-ood-1)</span> shows both <span class="mono">2.H2</span> and Full <span class="mono">7.SGD</span> breaking OOD rejection while <span class="mono">4.INT4+</span>, <span class="mono">5.CWSR</span>, and <span class="mono">8.QP8</span> preserve it; <span class="mono">#43</span> illustrates an honest residual error.</div>
</div>

<div class="fig-block">
  <img src="{img_data_uri('fig2_pareto_ood.png')}" alt="Figure 3" />
  <div class="fig-cap"><strong>FIG. 03.</strong> Parameter-efficiency Pareto frontier and Blind OOD safety–utility trade-off across all eight verified slots. Deterministic Slot 8 (<strong>CWSR-QP</strong>, red star, 453 weights) closes the entire +18.8 pp gap over isotropic CWSR (50.0% → 68.8%, +28/−0), matching Human–LLM Slot 4+ while preserving 85.7% Blind OOD (+19.9 pp above Slot 4+, +4.1 pp above Full SGD).</div>
</div>

<h3>6.2 Geometric Domain Retention, Per-Block Analysis, and Causal Circuits</h3>
<p>Table 2 and Figures 4–5 detail geometric retention across all four 10,000-sample shifted MNIST domains alongside exact per-block <i>R</i><sub>test</sub> accuracy (<span class="mono">b1–b4</span>). Across all four geometric shift families, deterministic Multi-Domain Slot 8 outperforms Full SGD on <span class="mono">Narrow</span> (93.6% vs. 93.5%), <span class="mono">Squashed</span> (92.1% vs. 91.1%), and <span class="mono">Rot ±45°</span> (88.2% vs. 87.1%) while matching Full SGD on freehand <span class="mono">b3</span> (75.0%) with 152× fewer edited weights. Table 3 documents the four primary causal synapse circuits isolated during Phase 1 interactive surgery.</p>

<div class="table-wrap">
  <div class="table-cap"><strong>TABLE 2.</strong> Multi-domain geometric retention (4×10k), Noise OOD (1k), and exact per-block <i>R</i><sub>test</sub> accuracy (<span class="mono">b1</span>: 11, <span class="mono">b2</span>: 12, <span class="mono">b3</span>: 12, <span class="mono">b4</span>: 13).</div>
  <table>
    <thead>
      <tr>
        <th>Model (Slot)</th>
        <th class="r">Clean</th>
        <th class="r">Narrow</th>
        <th class="r">Squashed</th>
        <th class="r">Rot ±45°</th>
        <th class="r">Thick</th>
        <th class="r">Noise OOD</th>
        <th class="r">b1 / b2 / b3 / b4 (R_test)</th>
      </tr>
    </thead>
    <tbody>
      <tr><td>1. Base CNN</td><td class="r">96.71%</td><td class="r">95.7%</td><td class="r">93.2%</td><td class="r"><strong>92.2%</strong></td><td class="r">89.5%</td><td class="r">98.8%</td><td class="r">9.1 / 8.3 / 16.7 / 7.7%</td></tr>
      <tr><td>2. Gemini 4 Hydrogen</td><td class="r">97.39%</td><td class="r">94.8%</td><td class="r">92.5%</td><td class="r">90.6%</td><td class="r">95.3%</td><td class="r">94.0%</td><td class="r">72.7 / 41.7 / 50.0 / 61.5%</td></tr>
      <tr><td>3. Interactive R1</td><td class="r">96.29%</td><td class="r">88.9%</td><td class="r">88.5%</td><td class="r">88.1%</td><td class="r">93.3%</td><td class="r">94.6%</td><td class="r">72.7 / 50.0 / 50.0 / 69.2%</td></tr>
      <tr><td>4. Interactive R2+</td><td class="r">96.29%</td><td class="r">90.2%</td><td class="r">86.9%</td><td class="r">87.5%</td><td class="r">93.0%</td><td class="r">95.5%</td><td class="r">90.9 / 50.0 / 66.7 / 69.2%</td></tr>
      <tr><td>5. CWSR P_⊥</td><td class="r">95.87%</td><td class="r">92.4%</td><td class="r">91.6%</td><td class="r">88.9%</td><td class="r">90.3%</td><td class="r">98.0%</td><td class="r">45.5 / 41.7 / 50.0 / 61.5%</td></tr>
      <tr class="sep"><td>6. +16 Growth</td><td class="r">96.93%</td><td class="r">95.0%</td><td class="r">92.3%</td><td class="r"><strong>92.0%</strong></td><td class="r">91.0%</td><td class="r"><strong>98.7%</strong></td><td class="r">100.0 / 58.3 / 66.7 / 76.9%</td></tr>
      <tr><td>7. Full SGD/Adam</td><td class="r">97.01%</td><td class="r">93.5%</td><td class="r">91.1%</td><td class="r">87.1%</td><td class="r">92.8%</td><td class="r">97.2%</td><td class="r">100.0 / 75.0 / 75.0 / 84.6%</td></tr>
      <tr class="sep hi-qp"><td>8. CWSR-QP (Eq. 2)</td><td class="r">96.17%</td><td class="r">93.6%</td><td class="r">92.1%</td><td class="r green">88.2%</td><td class="r">90.8%</td><td class="r">98.2%</td><td class="r">81.8 / 50.0 / <strong>75.0</strong> / 69.2%</td></tr>
    </tbody>
  </table>
</div>

<div class="table-wrap">
  <div class="table-cap"><strong>TABLE 3.</strong> Key causal <i>W</i><sub>head</sub> synapse circuits isolated during Phase 1 zero-SGD Interactive Surgery (Slots 3–4).</div>
  <table>
    <thead><tr><th style="width:22%;">Synapse Coordinates</th><th>Isolated Defect Mechanism &amp; Verified Surgical Patch</th></tr></thead>
    <tbody>
      <tr><td class="mono">w0[65], w0[60]</td><td>Negative weights (−0.37, −0.33) in Slot 2 suppressed boxed “0” into false Class 8 / Class 10; restoring sign recovered 4/4 “0” on <i>R</i><sub>test</sub>.</td></tr>
      <tr><td class="mono">w6[84], w6[65]</td><td>Negative <span class="mono">w6[84]</span> routed bare angular “6” (<span class="mono">b4</span>) into “5”; boosting <span class="mono">w6[84]</span> (+0.48) and <span class="mono">w6[65]</span> (+0.36) lifted held-out “6” to 4/4 (100%).</td></tr>
      <tr><td class="mono">w0[62], w0[84]</td><td>Over-boosted weights (+0.63, +0.62) in Slot 3 created a parasitic Class-0 attractor pulling “6” and “2”; calibrated suppression in Slot 4+ removed it.</td></tr>
      <tr><td class="mono">w7[61], w10[15,75,87]</td><td>Boosting <span class="mono">w7[61]</span> broke letter-“П” OOD rejection; protecting OOD detectors <i>j</i><sub>15</sub>, <i>j</i><sub>75</sub>, <i>j</i><sub>87</sub> lifted Blind OOD (57.7% → 65.8%) alongside 68.8% <i>R</i><sub>test</sub>.</td></tr>
    </tbody>
  </table>
</div>

<div class="fig-block">
  <img src="{img_data_uri('fig4_domain_histogram.png')}" alt="Figure 4" />
  <div class="fig-cap"><strong>FIG. 04.</strong> Multi-domain baseline hardening and complete 8-slot benchmark progression evaluated directly from <span class="mono">results.json</span> and <span class="mono">slot8b_multidomain_cwsr_qp_results.json</span>: (A) Base CNN (v3) improves Rot ±45° from 36.0% → 92.2% and Blind OOD from 16.3% → 88.8% over Naive Control (v2) prior to Repair Set <i>R</i>; (B) grouped progression across all eight verified slots showing Slot 8 CWSR-QP matching Slot 4+ on <i>R</i><sub>test</sub> (68.8%) while retaining 96.2% MNIST and 85.7% Blind OOD.</div>
</div>

<div class="fig-block">
  <img src="{img_data_uri('fig3_blocks_decomposition.png')}" alt="Figure 5" />
  <div class="fig-cap"><strong>FIG. 05.</strong> Per-block trajectories across Slots 1–8 and exact structural decomposition of the 10.4% → 83.3% recovery gap. Slot 8 CWSR-QP matches Full SGD on freehand <span class="mono">b3</span> (75.0%), while 80% of Full SGD’s net recovery (+58.3 pp) lies strictly within linear head <i>W</i><sub>head</sub> at 0 SGD.</div>
</div>

<div class="fig-block">
  <img src="{img_data_uri('fig5_mechanistic_weights.png')}" alt="Figure 6" />
  <div class="fig-cap"><strong>FIG. 06.</strong> Glass-box mechanistic weight audit decoded directly from frozen Float32 checkpoints: (A) all 16 frozen 3×3 <span class="mono">Conv1</span> stroke/edge filters with biases; (B) sparse Human–LLM surgery map Δ<i>W</i><sub>head</sub> (Slot 4+, 117 synapses); (C) deterministic Asymmetric CWSR-QP map Δ<i>W</i><sub>head</sub> (Slot 8, 453 null-space synapses) with red dotted markers indicating Γ<sub>OOD</sub>-protected Class-10 detectors.</div>
</div>

<h2><span class="sec-num">07</span>Discussion: Certification, Replay Ablation, and Limitations</h2>
<p><strong>Implications for Safety-Critical Certification (ISO 26262 / SOTIF).</strong> From an engineering certification standpoint, the most actionable result of this study is the separation between <i>discovery</i> and <i>deployment</i>. Interactive Human–LLM weight inspection (Slots 2–4) accelerates root-cause diagnosis of opaque perception failures by surfacing which specific latent units conflict with OOD rejection. However, production deployment in autonomous driving, robotics, or medical/industrial vision requires deterministic, reproducible updates with bounded regression. Asymmetric OOD-Constrained CWSR-QP (Slot 8) demonstrates that mechanistic insights obtained via dialogue can be distilled into a convex optimization problem solvable in seconds with provable null-space invariance (Δ<i>W</i> <i>U</i><sub>prin</sub> = 0) and explicit tail-risk constraints.</p>
<p><strong>Replay-Distribution Ablation and Limitations.</strong> Three empirical observations and limitations bound the current study:</p>
<ol>
  <li><strong>Necessity of Balanced Multi-Domain Replay (Ablation):</strong> An initial single-domain ablation of Eq. (2) (<span class="mono">experiment_v3/v3_r_cwsr_qp.json</span>) that evaluated internal CV exclusively on clean upright MNIST replay achieved the same 68.8% <i>R</i><sub>test</sub> (33/48) and 85.6% Blind OOD, but degraded Rot ±45° to 71.1% (−21.1 pp) and clean MNIST to 94.78% (−1.93 pp). Interleaving clean and training-distribution augmented digits inside 𝒟<sub>replayDig</sub> (Slot 8, <span class="mono">v3_r_cwsr_qp_md.json</span>) completely eliminates this drift—recovering +17.1 pp on Rot ±45° (88.2%, outperforming Full SGD’s 87.1%), +1.39 pp on clean MNIST (96.17%), and +5.3 pp on Narrow (93.6%) while preserving 68.8% <i>R</i><sub>test</sub> (+28/−0) and 85.7% Blind OOD. This confirms that the nominal anchor must span all geometric invariances certified in the base model.</li>
  <li><strong>Preprocessing &amp; Resolution Ceilings:</strong> Downsampling 280×280 strokes to 44×44 reduces 3–4 px lines to ~0.7 px sub-pixel traces that merge with bright dashed grids in shared <span class="mono">Conv1–Conv3</span> receptive fields, while integer <span class="mono">Math.round</span> COM centering ahead of stride-2 <span class="mono">Conv1</span> introduces ±1 px phase sensitivity.</li>
  <li><strong>Domain Scope and Broader Physical AI Trajectory:</strong> Repair Set <i>R</i> (<i>n</i> = 130) serves as a controlled, fully auditable single-domain visual stress-test. Future work extends this methodology to multi-domain visual perception hazards (reflections, glare, occlusion, and 3D spatial reasoning in vision-language models) and closed-loop autonomous driving OOD benchmarks.</li>
</ol>

<h2><span class="sec-num">08</span>Reproducibility and Cryptographic SHA-256 Registry</h2>
<p>All eight checkpoints, official MNIST archives, <span class="mono">data/repair_set_R.json</span>, training/evaluation scripts (<span class="mono">train_v3/</span>, <span class="mono">experiment_v3/run_slot8b_multidomain_cwsr_qp.ts</span>), and the standalone zero-API-key browser Float32 verification stand (<a href="https://digits.unseenengine.tech/">digits.unseenengine.tech</a>) are publicly archived in <a href="https://github.com/engineunseen/digits-weight-space-lab"><span class="mono">github.com/engineunseen/digits-weight-space-lab</span></a>. Running <span class="mono">python3 tests/verify_cnn_parity.py</span> independently verifies all 8 SHA-256 digests and confirms <strong>130/130 (100.00%)</strong> exact Float32 argmax agreement between pure-Python NumPy and browser TypeScript CNN inference across Slots 1, 4+, 5, and 8 (520/520 inferences, max |Δlogit| ≤ 10<sup>−4</sup>). Table 4 lists all eight verified SHA-256 digests and exact file sizes.</p>

<div class="table-wrap">
  <div class="table-cap"><strong>TABLE 4.</strong> Cryptographic SHA-256 registry of all eight verified checkpoints (Slots 1–7 frozen in <span class="mono">public/weights/</span>; Slot 8 in <span class="mono">experiment_v3/</span>).</div>
  <table>
    <thead><tr><th class="r">Slot</th><th>Checkpoint File</th><th>SHA-256 Digest</th><th class="r">Size (B)</th></tr></thead>
    <tbody>
      <tr><td class="r">1</td><td class="mono">public/weights/v3_reference_cnn.json</td><td class="mono">29ea83ccbd7f0f46820b3e77f9fd77fb0a9413f954f8abce62046f4ab1d9fc2a</td><td class="r">415,028</td></tr>
      <tr><td class="r">2</td><td class="mono">public/weights/v3_r_llm_direct.json</td><td class="mono">bad3dec865599a7013ff7507984d4fd9ae186b94ce5a682f76e783252e4b2772</td><td class="r">415,030</td></tr>
      <tr><td class="r">3</td><td class="mono">public/weights/v3_r_llm_interactive.json</td><td class="mono">2ebf11aec2db949aae3f01513fda03059e155921a40b6269e13c668b7290beb7</td><td class="r">415,033</td></tr>
      <tr><td class="r">4</td><td class="mono">public/weights/v3_r_llm_interactive_plus.json</td><td class="mono">f79baf98ba323aa588a270f412cb80a8ab5d7c4c5cdbe6ebe518543f1fbe9f3f</td><td class="r">415,038</td></tr>
      <tr><td class="r">5</td><td class="mono">public/weights/v3_r_cwsr.json</td><td class="mono">d3fe4d82725fa09579623b77a193947a18b2a556ab4df81134de38bff111b33c</td><td class="r">415,022</td></tr>
      <tr><td class="r">6</td><td class="mono">public/weights/v3_r_growth.json</td><td class="mono">e90f4f2cee58bdacb557a59c7fb4ce7b46dbacfdfe7c23f0c7e940401d84976f</td><td class="r">481,592</td></tr>
      <tr><td class="r">7</td><td class="mono">public/weights/v3_r_sgd.json</td><td class="mono">e76ad2ffff10246fc0327eb95ec854152d8ff8f2025187d66679b435b55668b6</td><td class="r">415,021</td></tr>
      <tr class="hi-qp"><td class="r">8</td><td class="mono">experiment_v3/v3_r_cwsr_qp_md.json</td><td class="mono">{SLOT8_SHA}</td><td class="r">415,028</td></tr>
    </tbody>
  </table>
</div>

<h2><span class="sec-num">09</span>References</h2>
<ol class="refs">
  <li>Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner, “Gradient-based learning applied to document recognition,” <i>Proceedings of the IEEE</i>, vol. 86, no. 11, pp. 2278–2324, 1998. doi:<a href="https://doi.org/10.1109/5.726791">10.1109/5.726791</a>.</li>
  <li>R. Takehi, J. Teoh, A. Zhang, and O. Khattab, “Sparks of weight-space programming: LLMs can natively read &amp; write neural network weights,” <i>MIT CSAIL Research Report</i>, Nov. 2026. <a href="https://rikiyat.github.io/blog/weight-space-programming/">rikiyat.github.io/blog/weight-space-programming</a>.</li>
  <li>A. G. Turtsevych, “Counterfactual Weight-Space Repair (CWSR): Mitigating Heavy-Tail Autonomous Driving Failures via Null-Space Projected Synapse Surgery,” <i>CERN Zenodo Preprint</i>, Nov. 2026. doi:<a href="https://doi.org/10.5281/zenodo.24178680">10.5281/zenodo.24178680</a>.</li>
  <li>K. Meng, D. Bau, A. Andonian, and Y. Belinkov, “Locating and editing factual associations in GPT,” <i>NeurIPS</i>, vol. 35, pp. 17359–17372, 2022.</li>
  <li>K. Meng, A. S. Sharma, A. J. Andonian, Y. Belinkov, and D. Bau, “Mass-editing memory in a transformer,” <i>ICLR</i>, 2023.</li>
  <li>G. Zeng, Y. Chen, B. Cui, and S. Yu, “Continual learning of context-dependent processing in neural networks,” <i>Nature Machine Intelligence</i>, vol. 1, no. 8, pp. 364–372, 2019.</li>
  <li>A. G. Howard et al., “MobileNets: Efficient convolutional neural networks for mobile vision applications,” <i>arXiv:1704.04861</i>, 2017.</li>
  <li>R. T. Rockafellar and S. Uryasev, “Optimization of conditional value-at-risk,” <i>Journal of Risk</i>, vol. 2, no. 3, pp. 21–41, 2000.</li>
  <li>Y. Chow, M. Ghavamzadeh, L. Janson, and M. Pavone, “Risk-constrained reinforcement learning with percentile risk criteria,” <i>JMLR</i>, vol. 18, no. 167, pp. 1–51, 2018.</li>
</ol>

</body>
</html>
"""


def find_browser() -> str | None:
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for c in candidates:
        if Path(c).exists():
            return c
    for cmd in ("msedge", "chrome"):
        p = shutil.which(cmd)
        if p:
            return p
    return None


def main() -> None:
    html_path = PAPER_DIR / "Turtsevych_2026_Vision_WSR_Preprint.html"
    pdf_path = PAPER_DIR / "Turtsevych_2026_Vision_WSR_Preprint.pdf"
    html_path.write_text(HTML, encoding="utf-8")

    browser = find_browser()
    if not browser:
        raise RuntimeError("Neither Microsoft Edge nor Google Chrome found for headless PDF printing.")

    cmd = [
        browser,
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if not pdf_path.exists() or pdf_path.stat().st_size < 10_000:
        raise RuntimeError(f"PDF print failed (rc={res.returncode}): {res.stderr}")
    print(f"Built full journal-grade Swiss PDF: {pdf_path} ({pdf_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
