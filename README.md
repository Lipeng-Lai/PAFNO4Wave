# 🌊 PAFNO4Wave

> **PAFNO: Progressively Autoregressive Fourier Neural Operator for Seismic Wavefield Simulations**
>
> *Official PyTorch implementation for our manuscript submitted to the Journal of Seismic Exploration.*

[![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-ee4c2c?logo=pytorch)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](#license)
[![Status](https://img.shields.io/badge/Wavefield-45--Step%20Rollout-009E73)](#visual-highlights-flatfault-a)

---

## ✨ What is PAFNO?

Autoregressive neural operators are a natural fit for time-domain seismic wavefield simulation, **but** standard teacher-forced models (`AFNO`) suffer from exposure bias: tiny phase and amplitude errors feed back into the next step and snow-ball over long rollouts.

**PAFNO** solves this with a simple, architecture-agnostic **progressive detached pushforward** training strategy:
- 🎯 **Start clean, then ramp up**: Training begins at $K=0$ (exact histories) to anchor sharp single-step wave physics, then smoothly expands the detached pre-unroll depth $K \in \{0, \ldots, 10\}$ via a normalized truncated-geometric schedule.
- 🛡️ **Robust optimization**: Uses the **Smooth $L_1$ loss** ($\delta=1$) to prevent localized high-amplitude residuals from destabilizing gradients.
- ⚡ **Higher OOD accuracy at lower training cost**: Matches uniform pushforward in-distribution, **beats it across all metrics on both out-of-distribution benchmarks (Marmousi & Otway)**, and cuts average training forward evaluations by **57.5%** (`2.55` vs. `6.00` calls/sample)!

### 🏗️ Framework Overview
<p align="center">
  <img src="paper_plot/assets/pafno_framework.png" width="88%" alt="PAFNO Framework Overview"/>
</p>

---

## 🎨 Visual Highlights (FlatFault-A)

### 1. Full Wavefield Snapshot ($t = 0.26\text{ s}$)
PAFNO faithfully preserves the leading wavefront, internal reflections, and fault-edge diffractions with noticeably cleaner residual maps than direct FNO and teacher-forced AFNO:

<p align="center">
  <img src="paper_plot/assets/flatfault_a_wavefield.png" width="90%" alt="FlatFault-A Full Wavefield Comparison"/>
</p>

### 2. Synthetic Surface Shot Gather ($z = 0\text{ m}$)
On the recorded surface seismograms, FNO loses most late reflections after $t=0.20\text{ s}$, while PAFNO cuts the multi-sample FlatFault-A shot-gather $\text{Rel } L_2$ by **40.2%** relative to AFNO:

<p align="center">
  <img src="paper_plot/assets/flatfault_a_shot_gather.png" width="90%" alt="FlatFault-A Surface Shot Gather Comparison"/>
</p>

---

## 📊 Quantitative Summary (45-Step Rollout, $\text{Rel } L_2$)

| Dataset ($M$) | FNO | AFNO ($K=0$) | Fixed ($K=1$) | Fixed ($K=2$) | Fixed ($K=5$) | Uniform ($K\in\{0,\ldots,10\}$) | **PAFNO (Progressive)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Style-A** (80, ID) | 0.5447 | 0.1542 | 4958.2 | 12.88 | 0.3051 | **0.1085** | 0.1096 |
| **FlatFault-A** (80, ID) | 0.5470 | 0.2808 | 11086 | 31.35 | 0.3803 | **0.1987** | 0.2016 |
| **Marmousi subregion** (4, OOD) | 0.5169 | 0.2314 | 1936.5 | 4.8406 | 0.3480 | 0.1918 | **0.1851** |
| **Otway** (4, OOD) | 0.5009 | 0.2607 | 6037.2 | 16.58 | 0.4272 | 0.2267 | **0.2164** |

> All models share the exact same 4-layer 2D FNO backbone ($\approx 9.6\text{ M}$ parameters). Full mean $\pm$ std tables (both full wavefield and surface shot gather) are saved in [`paper_plot/seimisc_record/table1_unified_metrics.json`](paper_plot/seimisc_record/table1_unified_metrics.json).

---

## 🚀 Quick Start

### 1. Environment Setup
```bash
conda create -n pafno python=3.10 -y
conda activate pafno
pip install torch neuraloperator==1.0.2 omegaconf deepwave numpy matplotlib
```

### 2. Training
```bash
# Train PAFNO (progressive truncated-geometric pushforward)
python -u PAFNO/train_openfwi.py configs/openfwi/PAFNO.yaml

# Train pushforward ablations (K=1, K=2, K=5, Uniform)
python -u PAFNO/train_openfwi.py configs/openfwi/PAFNO_fixed_k5.yaml
python -u PAFNO/train_openfwi.py configs/openfwi/PAFNO_uniform_k10.yaml

# Train baselines (direct FNO / teacher-forced AFNO)
python -u FNO/train_openfwi.py
python -u AFNO/train_openfwi.py
```

### 3. Evaluation & Plotting
```bash
# Multi-dataset quantitative & ablation evaluation (Table 1)
python paper_plot/seimisc_record/eval_table2_ablation.py

# Efficiency benchmark vs. Deepwave GPU solver (Table 2)
python paper_plot/05_efficiency/benchmark_efficiency.py
```

---

## 📁 Repository Structure

```text
PAFNO4Wave/
├── configs/openfwi/          # YAML configs for FNO, AFNO, PAFNO, and ablations
├── models/                   # 2D FNO backbone
├── utils/                    # Progressive pushforward trainer, datasets, and checkpointing
├── FNO/  AFNO/  PAFNO/       # Training entry points
├── scripts/                  # HPC / batch launch scripts
├── checkpoint/openfwi/       # Saved training logs and configs (weights excluded from Git)
└── paper_plot/               # Evaluation & publication figure scripts
```

*(Note: Pretrained `.pth` weights and raw OpenFWI/OOD `.npy` datasets are excluded from this repository to keep it lightweight. OpenFWI velocity models can be downloaded from [OpenFWI](https://openfwi-lanl.github.io/).)*

---

## 📬 Contact & Citation

If you find this code helpful for your seismic modeling or neural-operator research, feel free to ⭐ star the repo or open an issue!
