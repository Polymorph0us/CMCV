# Cross-Modal Consistency Verification (CMCV) for Vision RAG

[![CI](https://img.shields.io/badge/CI-ruff%20%2B%20pytest-blue)](#testing--verification)
[![Python](https://img.shields.io/badge/Python-3.10%2B-green)](#installation)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official reference implementation of:

> **Cross-Modal Consistency Verification for Fine-Grained Hallucination Detection and Mitigation in Vision Retrieval-Augmented Generation**  
> **Authors:** Keerthan D, Akash M, Sanjay G — *Saveetha Engineering College (Autonomous), Chennai, India*

---

## Overview

Vision Retrieval-Augmented Generation (Vision RAG) systems retrieve visual pages (documents, charts, diagrams, scenes) and condition a Vision-Language Model (VLM) on multi-page evidence plus dialogue history. Standard VLMs remain prone to fine-grained **object**, **attribute**, **count**, **spatial**, and **OCR/numeric** hallucinations—and unmitigated errors persist into future dialogue turns (**History-Induced Drift**).

**CMCV** introduces a decoupled, 4-stage post-hoc verification and deterministic span-mitigation pipeline (**Algorithm 1**) that returns calibrated dual evidence $(\sigma_{ij}^+, \sigma_{ij}^-) \in [0, 1]^2$, enforces strict `(0.0, 0.0)` abstention whenever a verifier cannot judge, adjusts acceptance thresholds for multi-page scope size $|J_i|$, applies right-to-left template span edits without free-form LLM rewriting, and maintains verified-only dialogue history $H_t$.

```mermaid
flowchart LR
    Q["Query q_t + Verified History H_{t-1}"] --> R["Retriever (ColPali / VisRAG / LocalPatch)"]
    R --> G["Generator G -> Draft y_t"]
    G --> S1["Stage 1: Decoupled Decomposer D + Span Aligner (Eq. 1)"]
    S1 --> S2["Stage 2: Typed Verifiers (obj, cnt, spa, attr, ocr) -> (σ+, σ-)"]
    S2 --> S3["Stage 3: Calibrator + Scope-Aware Aggregator (Eqs. 6–8)"]
    S3 --> S4["Stage 4: Right-to-Left Template Editor + Re-Verify (Eq. 9)"]
    S4 --> OUT["Mitigated y^_t + Provenance Ledger + Updated H_t"]
```

---

## Core Mathematical Formulation

1. **Stage 1 — Typed Atomic Claim Decomposition (Eq. 1):**  
   Extracts $a_i = (c_i, \tau_i, s_i)$ with $\tau_i \in \{\text{obj}, \text{attr}, \text{cnt}, \text{spa}, \text{ocr}\}$ and exact/fuzzy aligned character spans $s_i = [l_i, r_i) \subseteq [0, |y_t|)$, resolving explicit page/figure scope $P_i \subseteq \{1..k\}$ (or $J_i = \{1..k\}$ when unscoped) and excluding non-visual connectives.
2. **Stage 2 — Typed Evidence-Routed Verifiers:**
   - **Global Invariant:** Whenever a verifier cannot judge (missing anchor, non-exclusive attribute, low grounding $g < \gamma_g$, near-tie spatial dead zone $|m_r| < \mu$, crowding/range overflow, quality degradation, or unscoped absence), it returns $(0.0, 0.0)$ with a structured `CauseTag`.
   - **Count (`cnt`, Eq. 2):** Exact $O(|B|^2)$ Poisson-binomial dynamic programming after NMS:
     $$P(N_{ij}=n) = \sum_{S \subseteq B_{ij},\, |S|=n} \prod_{b \in S}\tilde{p}(b) \prod_{b \notin S}(1-\tilde{p}(b))$$
     Multi-page totals deduplicate near-duplicate pages via perceptual dHash / cosine similarity and convolve per-page PMFs (`np.convolve`).
   - **Spatial (`spa`, Eq. 3):** Evaluated only when both entities are grounded on the same page with $g_1, g_2 \ge \gamma_g$. Computes directional margin $m_r(b_1, b_2) = \delta_r \frac{c(b_2) - c(b_1)}{D}$ or containment $m_{\text{inside}}(b_1, b_2) = 2\cdot\text{IoA}(b_1, b_2) - 1$, returning $\sigma^+ = g\mathbb{I}[m_r \ge \mu]$, $\sigma^- = g\mathbb{I}[m_r \le -\mu]$, and $(0, 0)$ inside dead zone $|m_r| < \mu$.
   - **Attribute (`attr`, Eq. 4):** Crops only the grounded bounding box $x$ and computes mutually exclusive softmax over $\{a\} \cup \mathcal{A}^-$:
     $$\hat{s}_a = \frac{\exp(\kappa \cos(f_{\text{img}}(x), f_{\text{txt}}(a)))}{\sum_{a' \in \{a\} \cup \mathcal{A}^-} \exp(\kappa \cos(f_{\text{img}}(x), f_{\text{txt}}(a')))}$$
   - **OCR & Numeric (`ocr`, Eq. 5):** Unicode NFKC normalization, layout-anchor matching, unit/scale parsing, and tolerance check $|\hat{x} - x| \le \max(\epsilon_{\text{abs}}, \epsilon_{\text{rel}}|x|)$ (distinguishing exact rounding from explicit approximate qualifiers).
3. **Stage 3 — Calibration & Scope-Dependent Aggregation (Eqs. 6–8):**
   - Per-type Temperature Scaling / Isotonic Regression with Wilson LCB threshold fitting.
   - Max-pool aggregation $S_i^+ = \max_{j \in J_i} \sigma_{ij}^+$, $S_i^- = \max_{j \in J_i} \sigma_{ij}^-$ (Eq. 6).
   - Scope-dependent threshold $\theta_\tau^+(|J_i|)$ controlling the multi-page union false-positive rate $1 - (1-\alpha_\tau)^{|J_i|}$ via per-page budget $1 - (1-\epsilon)^{1/|J_i|}$ (Eq. 7).
   - Three-way verdict (Eq. 8): `Supported`, `Contradicted`, or `Unverifiable`.
4. **Stage 4 — Deterministic Span Mitigation & Verified-Only History (Eq. 9):**
   - Right-to-left template span substitution/excision/hedging, single re-verification pass, non-factual hedge exclusion from retrieval queries, and verified-only history $H_t = H_{t-1} \cup \{(q_t, \hat{y}_t)\}$.
5. **History-Induced Drift Rate (Eq. 10):**
   $$DR = \frac{1}{N(T-1)} \sum_{n=1}^N \sum_{t=2}^T \mathbb{I}\!\left[\mathcal{E}(y_{n,t}^{\text{sys}}) > 0 \;\wedge\; \mathcal{E}(y_{n,t}^*) = 0\right]$$

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Optional extras for GPU vision/VLM models and PaddleOCR:
```bash
pip install -e ".[gpu,ocr,dev]"
```

---

## Quickstart & Table 4 Worked Example

Reproduce the **Table 4 worked example** end-to-end on rendered PNG pages using the CPU reference backends:

```bash
python scripts/demo_worked_example.py
```

Observed execution output:
```text
Draft y_t:     There are three blue bars on page 2, the legend is at the left of the plot on page 2, and the 2023 value is 4.5 on page 2. A dashed trend line is shown.
Mitigated y^t: There are four blue bars on page 2, the legend is at the right of the plot on page 2, and the 2023 value is 4.5 on page 2. [unverified: A dashed trend line is shown].
```

### CLI Commands

```bash
# Verify a draft response against one or more page images
cmcv verify -i page1.png -i page2.png -d "There are three blue bars on page 2."

# Fit per-type calibrators + Wilson LCB thresholds
cmcv calibrate --input calibration_samples.json --method temperature --epsilon 0.05

# Run the self-contained local CPU benchmark
cmcv bench --mode local --out-dir results

# Generate analytical Fig. 2 and benchmark PNG charts
cmcv plot --results-dir results --assets-dir assets
```

---

## Local Controlled Benchmark (CPU Reference Backend)

> **Scope Notice:** The metrics below are measured directly in this workspace using `python benchmarks/run_local_benchmark.py` on **self-contained rendered PNG visual scenes, bar charts, and KPI document tables** with the CPU pixel/OCR reference backends (`src/cmcv/verifiers/cpu_backends.py`). They verify end-to-end algorithmic correctness and ablation behavior, and are **not** public POPE/DocVQA/HallusionBench GPU numbers.

### Summary Metrics (`results/local_benchmark_results.json`)

| Metric | Measured Value |
| --- | ---: |
| Clean Split Exact Accuracy | **0.9524** |
| Clean Split Contradicted F1 | **1.0000** |
| Clean Split Supported F1 | **0.9565** |
| Clean Split False-Correction Rate (FCR) | **0.0000** |
| Degraded Split Abstention Accuracy (Blur / Low-Res / Gold-Removed) | **1.0000** |
| Combined Score ECE | **0.1135** |
| R4 History-Induced Drift `DR` (Full CMCV, Verified-Only History Eq. 9) | **0.0000** |
| R4 History-Induced Drift `DR` (Full History Ablation) | **1.0000** |
| Mean Verification Latency per Turn (Uncached -> Index-Time Cached) | **398.76 ms -> 82.15 ms** |

### Table 6 Ablation Study (`results/ablation_summary.csv`)

| Variant | Exact Acc. | Contradicted F1 | Supported F1 | Abstention Acc. | FCR | Span IoU | ECE | McNemar $p$ vs. Full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full CMCV** | **0.9600** | **1.0000** | **0.9565** | **1.0000** | **0.0000** | 0.9613 | 0.1135 | 1.0000 |
| `no_typed_routing` | 0.6000 | 0.3333 | 0.6429 | 0.6250 | 0.0000 | 0.9613 | 0.2884 | 0.0039 |
| `no_geometry_layer` | 0.8800 | 0.7500 | 0.8800 | 1.0000 | 0.0000 | 0.9613 | 0.0934 | 0.5000 |
| `binary_verdict` | 0.6800 | 1.0000 | 0.7500 | 0.0000 | 0.0000 | 0.9613 | 0.0832 | 0.0391 |
| `fixed_theta_plus` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.9613 | 0.1223 | 1.0000 |
| `no_page_binding` | 0.9200 | 1.0000 | 0.9167 | 0.8750 | 0.0000 | 0.9613 | 0.0569 | 1.0000 |
| `full_history` *(single-turn)* | 0.9600 | 1.0000 | 0.9565 | 1.0000 | 0.0000 | 0.9613 | 0.1135 | 1.0000 |

### R4 Multi-Turn Dialogue Drift (`results/r4_drift.csv`, 12 dialogues $\times$ 5 turns)

| Turn | Full CMCV (Verified-Only History, Eq. 9) | Full History Ablation |
| --- | ---: | ---: |
| T1 | 0.0000 | 0.0000 |
| T2 | 0.0000 | 1.0000 |
| T3 | 0.0000 | 1.0000 |
| T4 | 0.0000 | 1.0000 |
| T5 | 0.0000 | 1.0000 |

### Per-Stage Latency Breakdown (`results/latency_breakdown.csv`)

| Stage | Uncached (ms) | Index-Time Cached (ms) |
| --- | ---: | ---: |
| Stage 1: Decompose & Align | 0.994 | 0.842 |
| Stage 2: Typed Verification | 251.361 | 57.953 |
| Stage 3: Calibrate & Aggregate | 0.278 | 0.253 |
| Stage 4: Mitigate Span Edits | 0.210 | 0.157 |
| Stage 4: Single Re-Verification | 145.919 | 22.945 |
| **Total CMCV Verification** | **398.762** | **82.151** |

### Generated Figures (`assets/`)

![Analytical Multi-Page Aggregation Curves (Fig. 2)](assets/fig2_analytical_aggregation.png)
![Table 6 Ablation Comparison](assets/ablation_comparison.png)
![R4 Multi-Turn Dialogue Drift](assets/multiturn_drift.png)
![Per-Stage Latency Breakdown](assets/latency_breakdown.png)

---

## Full Public Benchmark Suite (R1–R4, GPU)

Public Vision-RAG benchmarks (**R1: POPE / CHAIR**, **R2: HallusionBench**, **R3: DocVQA / InfographicVQA with distractors $k \in \{1,3,6,10\}$ & gold-removed split**, **R4: multi-turn dialogues**) are fully wired in [`benchmarks/regimes.py`](benchmarks/regimes.py) with GPU retrievers (`ColPaliRetriever`, `VisRAGRetriever`), `Qwen25VLGenerator`, `GroundingDINODetector`, `CLIPAttributeEncoder`, and `PaddleOCR`. They have not yet been executed on external GPU datasets in this repository.

To run them once datasets and `cmcv[gpu,ocr]` are installed:

```bash
# R1: Object & Attribute Hallucination (POPE / CHAIR)
cmcv bench --mode r1 --data-dir /path/to/pope_or_chair --out-dir results

# R2: Spatial, Count & Subtle Visual Edits (HallusionBench)
cmcv bench --mode r2 --data-dir /path/to/hallusion_bench --out-dir results

# R3: Multi-Page DocVQA / InfographicVQA (distractors k in {1,3,6,10} & gold-removed)
cmcv bench --mode r3 --data-dir /path/to/docvqa --out-dir results

# R4: Multi-Turn Dialogue Drift
cmcv bench --mode r4 --data-dir /path/to/dialogues_r4 --out-dir results
```

---

## Testing & Verification

Run linting, unit/integration tests (`21` tests covering Eqs. 1–10 and all 6 Table 6 ablations), the worked example, benchmark suite, and figure generator:

```bash
ruff check src benchmarks scripts tests
pytest -v
python scripts/demo_worked_example.py
python benchmarks/run_local_benchmark.py
python scripts/generate_paper_figures.py
```

---

## BibTeX Citation

```bibtex
@inproceedings{keerthan2026cmcv,
  title     = {Cross-Modal Consistency Verification for Fine-Grained Hallucination Detection and Mitigation in Vision Retrieval-Augmented Generation},
  author    = {Keerthan, D. and Akash, M. and Sanjay, G.},
  booktitle = {Proceedings of Vision RAG & Multimodal Verification},
  year      = {2026},
  institution = {Saveetha Engineering College (Autonomous), Chennai, India}
}
```
