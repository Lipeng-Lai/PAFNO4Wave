# Wavefield simulation efficiency benchmark

This benchmark compares FNO, PAFNO, Deepwave GPU, and Deepwave CPU for one
source. It reads
the first 10 migrated 70 x 70 OpenFWI velocity models, interpolates them to
100 x 100, 200 x 200, 300 x 300, and 400 x 400, and excludes data loading,
interpolation, model loading, and host-to-device transfer from the timing.

Each method is warmed up before repeated measurements. FNO produces the full
sequence in one forward pass, whereas PAFNO performs 45 autoregressive
one-step calls after a five-frame zero-history initialization. The neural
benchmarks use `(batch, nx, nz, ns, channels)` with `ns=1`. Deepwave uses the
same single-source batch, 500 internal time steps, and retains every tenth
snapshot. Models are randomly initialized for this efficiency-only comparison;
checkpoints are not loaded.

Run from the repository root:

```bash
python paper_plot/05_efficiency/benchmark_efficiency.py \
  --model-count 10 --resolutions 100 200 300 400 \
  --repeats 3 --warmup 1 --cpu-threads 8
```

Regenerate the figure from the saved measurements:

```bash
python paper_plot/05_efficiency/plot_efficiency.py
```

The directory contains the raw timing CSV, summary JSON, and the PDF used by
the paper.

## 128x128, 60-frame benchmark

The 128x128 experiment uses the generated `openfwi_dataset_128` data, the
first 10 velocity models, all four source positions, five zero-history input
frames, and 55 PAFNO predictions. Deepwave uses `dt=0.001 s`, 720 internal
steps, and saves 60 frames at `dt_save=0.012 s`.

```bash
python paper_plot/05_efficiency/benchmark_efficiency_128.py \
  --model-count 10 --repeats 3 --warmup 1 --cpu-threads 8
```

This writes `efficiency_128_raw.csv`, `efficiency_128_metrics.json`, and the
timing/speedup figures in this directory. The plotting command can be rerun
without repeating the simulations:

```bash
python paper_plot/05_efficiency/plot_efficiency_128.py
```

## Random LOLA latent-space benchmark

`benchmark_efficiency_latent.py` imports the LOLA autoencoder, velocity
encoder, and latent propagator structure from `LatentSpaceWave`, initializes
all weights randomly, packs the four `dataset_128` sources into four input
channels for LOLA and PAFNO, and measures encoding, 55 latent rollouts,
decoding, and the two neural methods against four serial Deepwave calls (one
source per call) on the same models:

The compact configuration uses an `8×8` latent grid and a propagator with
`hidden_size=128`, `depth=2`, and `ffn_ratio=2`.

```bash
conda run -n forward_test python paper_plot/05_efficiency/benchmark_efficiency_latent.py \
  --model-count 10 --repeats 3 --warmup 1 --cpu-threads 2
```

The measured latent benchmark is saved as `efficiency_latent_raw.csv` and
`efficiency_latent_metrics.json`.

For the four-frame input and two-frame prediction experiment, use:

```bash
conda run -n forward_test python paper_plot/05_efficiency/benchmark_efficiency_latent_4to2.py \
  --model-count 10 --repeats 5 --warmup 3 --cpu-threads 2
```

This variant uses 4 history frames and 2 output frames per neural-network
call, so 56 predicted frames are produced in 28 autoregressive calls.
