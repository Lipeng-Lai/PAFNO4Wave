from __future__ import annotations

import json
from pathlib import Path
import statistics
import sys

import deepwave
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
EFF_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.get_config import get_config  # noqa: E402
from models import build_model  # noqa: E402


RESOLUTIONS = (100, 200, 300, 400)
MODEL_COUNT = 10
WARMUP = 5
REPEATS = 5
DT = 0.001
FREQ = 20.0
PEAK_TIME = 0.04
PML_WIDTH = 20
ACCURACY = 4
HISTORY_STEPS = 5
ROLLOUT_STEPS = 45


def time_cuda(fn, warmup: int = WARMUP, repeats: int = REPEATS) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(repeats):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times_ms.append(float(start.elapsed_time(end)))
    return times_ms


def main() -> None:
    device = torch.device("cuda")
    fno_cfg = get_config(ROOT / "configs/openfwi/FNO.yaml")
    pafno_cfg = get_config(ROOT / "configs/openfwi/PAFNO.yaml")

    fno_model = build_model(fno_cfg).to(device).eval()
    pafno_model = build_model(pafno_cfg).to(device).eval()

    arr = np.load(ROOT / "dataset/test/CurveVel-B.npy", mmap_mode="r")
    src_amp_500 = deepwave.wavelets.ricker(FREQ, 500, DT, PEAK_TIME).reshape(1, 1, 500).to(device)
    src_amp_50 = deepwave.wavelets.ricker(FREQ, 50, DT, PEAK_TIME).reshape(1, 1, 50).to(device)

    results = {}
    with torch.inference_mode():
        for res in RESOLUTIONS:
            print(f"Benchmarking {res}x{res}...", flush=True)
            sx = int(round(31 * res / 70.0))
            sz = int(round(2 * res / 70.0))
            src_loc = torch.tensor([[[sz, sx]]], dtype=torch.long, device=device)

            dw500_all, dw50_all, fno_all, pafno_all = [], [], [], []
            for idx in range(MODEL_COUNT):
                vel70 = np.asarray(arr[idx, 0].T, dtype=np.float32).copy()
                v_t = torch.from_numpy(vel70)[None, None]
                v_res_xz = F.interpolate(v_t, size=(res, res), mode="bilinear", align_corners=True)[0, 0]
                v_dw = v_res_xz.T.contiguous().to(device)

                v_nn = (v_res_xz / float(fno_cfg.data.velocity_scale)).to(device)[None, ..., None]
                src_mask = torch.zeros_like(v_nn)
                src_mask[0, sx, sz, 0] = 1.0
                fno_in = torch.cat((v_nn, src_mask), dim=-1)
                init_hist = torch.zeros((1, res, res, HISTORY_STEPS), dtype=torch.float32, device=device)

                def run_dw500():
                    snaps = []
                    def cap(state):
                        if state.step > 0:
                            snaps.append(state.get_wavefield("wavefield_0"))
                    deepwave.scalar(
                        v_dw, 10.0, DT,
                        source_amplitudes=src_amp_500,
                        source_locations=src_loc,
                        accuracy=ACCURACY, pml_width=PML_WIDTH, pml_freq=FREQ,
                        forward_callback=cap, callback_frequency=10,
                        storage_mode="none",
                    )

                def run_dw50():
                    snaps = []
                    def cap(state):
                        if state.step > 0:
                            snaps.append(state.get_wavefield("wavefield_0"))
                    deepwave.scalar(
                        v_dw, 10.0, DT,
                        source_amplitudes=src_amp_50,
                        source_locations=src_loc,
                        accuracy=ACCURACY, pml_width=PML_WIDTH, pml_freq=FREQ,
                        forward_callback=cap, callback_frequency=10,
                        storage_mode="none",
                    )

                def run_fno():
                    _ = fno_model(fno_in)

                def run_pafno():
                    hist = init_hist
                    for _ in range(ROLLOUT_STEPS):
                        nxt = pafno_model(torch.cat((v_nn, hist), dim=-1))
                        hist = torch.cat((hist[..., 1:], nxt), dim=-1)

                w = WARMUP if idx == 0 else 2
                dw500_all.extend(time_cuda(run_dw500, warmup=w, repeats=REPEATS))
                dw50_all.extend(time_cuda(run_dw50, warmup=w, repeats=REPEATS))
                fno_all.extend(time_cuda(run_fno, warmup=w, repeats=REPEATS))
                pafno_all.extend(time_cuda(run_pafno, warmup=w, repeats=REPEATS))

            def stats(xs):
                return {
                    "median_ms": round(statistics.median(xs), 2),
                    "mean_ms": round(statistics.mean(xs), 2),
                    "std_ms": round(statistics.stdev(xs), 2),
                }

            dw500_s = stats(dw500_all)
            dw50_s = stats(dw50_all)
            fno_s = stats(fno_all)
            pafno_s = stats(pafno_all)
            tot_med = round(pafno_s["median_ms"] + dw50_s["median_ms"], 2)

            base = dw500_s["median_ms"]
            results[f"{res}x{res}"] = {
                "Deepwave_GPU_500": {**dw500_s, "speedup": 1.00},
                "Deepwave_GPU_init5": {**dw50_s, "speedup": None},
                "FNO": {**fno_s, "speedup": round(base / fno_s["median_ms"], 2)},
                "PAFNO_45": {**pafno_s, "speedup": round(base / pafno_s["median_ms"], 2)},
                "PAFNO_total": {
                    "median_ms": tot_med,
                    "speedup": round(base / tot_med, 2),
                    "init_share_pct": round(dw50_s["median_ms"] / tot_med * 100.0, 2),
                },
            }

    out_path = EFF_DIR / "gpu_clean_efficiency_metrics.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
