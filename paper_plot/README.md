# 🎨 Reproducing the paper figures

This directory contains the compact plotting and evaluation package used by
PAFNO4Wave. Existing metrics and publication-ready PDFs are included, so
figures based only on saved logs or CSV files can be regenerated without
retraining the models.

Run the following commands from the repository root.

## 📉 01 — Loss curves

Reads the bundled FNO, AFNO, and PAFNO training logs:

```bash
python paper_plot/01_loss/plot_loss.py
```

## 🌊 02 — OpenFWI wavefield comparisons

Evaluate the four selected OpenFWI cases at the training resolution:

```bash
python paper_plot/02_openfwi/run_all.py
```

Evaluate the same cases at 140 x 140:

```bash
python paper_plot/02_openfwi/run_resolution.py
```

These commands load all three neural operators and run Deepwave reference
simulations. A CUDA-capable GPU is recommended.

## 🌍 03 — Out-of-distribution comparisons

Evaluate Marmousi, SEG/EAGE Salt, Overthrust, and Otway at 70 x 70 and
140 x 140:

```bash
python paper_plot/03_OOD/run_all.py
python paper_plot/03_OOD/run_resolution.py
```

## 📈 04 — Autoregressive error curves

Recompute AFNO and PAFNO relative-L2 rollouts, then compute RMSE and recreate
the combined figures:

```bash
python paper_plot/04_autoregressive/run_all.py --suite all
python paper_plot/04_autoregressive/autoregressive_rmse.py
python paper_plot/04_autoregressive/plot_openfwi_rmse_rel_l2.py
python paper_plot/04_autoregressive/plot_ood_rmse_rel_l2.py
```

If the bundled CSV files are unchanged, the final two plotting commands are
sufficient.

## ⚡ 05 — Efficiency comparison

Regenerate the figure from the bundled timing measurements:

```bash
python paper_plot/05_efficiency/plot_efficiency.py
```

Rerun the complete benchmark when new timing measurements are required:

```bash
python paper_plot/05_efficiency/benchmark_efficiency.py \
  --model-count 10 --resolutions 100 200 300 400 \
  --repeats 3 --warmup 1 --cpu-threads 8
```

The full benchmark requires CUDA and measures FNO, PAFNO, Deepwave GPU, and
Deepwave CPU after method-specific warm-up.

## ⏱️ 06 — OpenFWI time evolution

Create two side-by-side 3×4 panels for FlatFault-B and FlatFault-A at steps 12,
18, 24 and 30 (0.12–0.30 s): panel (a) contains AFNO and panel (b) contains
PAFNO; each panel also shows Ground Truth and its residual.

```bash
python paper_plot/06_openfwi_time/plot_time_evolution.py
```

The script uses the same 70×70 cases, sources, samples, and 1200-dpi export
style as the figures in `02_openfwi`, and writes only the time-domain panels
(`*_time.pdf/png`).

## 🧩 Method diagrams

- [`1.pdf`](1.pdf): single-step PAFNO wavefield-evolution framework.
- [`2.pdf`](2.pdf): detached pushforward training and gradient flow.

The lightweight PNG files in `assets/` are README previews generated from the
original PDFs; the PDFs remain the authoritative figures.
