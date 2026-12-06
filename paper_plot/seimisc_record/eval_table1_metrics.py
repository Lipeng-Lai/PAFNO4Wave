from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "paper_plot/02_openfwi") not in sys.path:
    sys.path.insert(0, str(ROOT / "paper_plot/02_openfwi"))

from generalization_common import (  # noqa: E402
    METHODS,
    _load_model,
    _simulate_wavefield,
)


HISTORY_STEPS = 5
RECEIVER_Z = 0
OPENFWI_SOURCES_X = (21, 31, 41, 51)
MARMOUSI_SOURCES_X = (21, 31, 41, 51)
SOURCE_Z = 2
STYLE_A_PATH = ROOT / "dataset/test/Style-A.npy"
STYLE_A_INDICES = tuple(range(0, 500, 25))      # 20 unseen models x 4 sources = 80 pairs
FLATFAULT_A_INDICES = tuple(range(0, 500, 25))  # 20 unseen models x 4 sources = 80 pairs

OUTPUT_JSON = OUT_DIR / "table1_metrics.json"


def _evaluate_cases(
    cases: list[tuple[np.ndarray, int, int, str]],
    models: dict,
    mean: float,
    std: float,
    device: torch.device,
) -> dict:
    per_method = {
        name: {
            "wf_rel_l2": [],
            "wf_rmse": [],
            "wf_mse": [],
            "rec_rel_l2": [],
            "rec_rmse": [],
            "rec_mse": [],
        }
        for name in ("FNO", "AFNO", "PAFNO")
    }

    with torch.inference_mode():
        for velocity, sx, sz, _label in cases:
            truth = _simulate_wavefield(velocity, sx, sz, device)
            norm_wf = ((truth - mean) / std).astype(np.float32)

            gt_wf = truth[HISTORY_STEPS:]  # (45, nx, nz)
            gt_rec = gt_wf[:, :, RECEIVER_Z]  # (45, nx)
            gt_wf_norms = np.linalg.norm(gt_wf.reshape(gt_wf.shape[0], -1), axis=1)
            gt_rec_norm = float(np.linalg.norm(gt_rec))

            for name, (model, cfg) in models.items():
                v_in = torch.from_numpy(
                    (velocity / float(cfg.data.velocity_scale)).astype(np.float32)
                ).to(device)[None, ..., None]

                if name == "FNO":
                    src = torch.zeros_like(v_in)
                    src[0, sx, sz, 0] = 1.0
                    pred = model(torch.cat((v_in, src), dim=-1))[0]
                else:
                    h = int(cfg.data.history_steps)
                    hist = torch.from_numpy(
                        norm_wf[:h].transpose(1, 2, 0)
                    ).to(device)[None]
                    frames = [hist]
                    for _ in range(h, truth.shape[0]):
                        fr = model(torch.cat((v_in, hist), dim=-1))
                        frames.append(fr)
                        hist = torch.cat((hist[..., 1:], fr), dim=-1)
                    pred = torch.cat(frames, dim=-1)[0]

                pred_np = pred.cpu().numpy().transpose(2, 0, 1) * std + mean
                p_wf = pred_np[HISTORY_STEPS:]
                p_rec = p_wf[:, :, RECEIVER_Z]

                diff_wf = p_wf - gt_wf
                diff_wf_flat = diff_wf.reshape(diff_wf.shape[0], -1)
                step_rel_l2 = np.linalg.norm(diff_wf_flat, axis=1) / gt_wf_norms
                step_mse = np.mean(diff_wf_flat**2, axis=1)
                step_rmse = np.sqrt(step_mse)

                diff_rec = p_rec - gt_rec
                rec_rel_l2 = float(np.linalg.norm(diff_rec) / gt_rec_norm)
                rec_mse = float(np.mean(diff_rec**2))
                rec_rmse = float(np.sqrt(rec_mse))

                per_method[name]["wf_rel_l2"].append(float(np.mean(step_rel_l2)))
                per_method[name]["wf_rmse"].append(float(np.mean(step_rmse)))
                per_method[name]["wf_mse"].append(float(np.mean(step_mse)))
                per_method[name]["rec_rel_l2"].append(rec_rel_l2)
                per_method[name]["rec_rmse"].append(rec_rmse)
                per_method[name]["rec_mse"].append(rec_mse)

    summary = {"num_samples": len(cases), "methods": {}}
    for name, m in per_method.items():
        summary["methods"][name] = {
            k: {
                "mean": float(np.mean(v)),
                "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
            }
            for k, v in m.items()
        }
    return summary


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(ROOT / "checkpoint/openfwi/normalization.npz") as stats:
        mean, std = float(stats["w_mean"]), float(stats["w_std"])

    models = {
        name: _load_model(cfg_p, ckpt_p, device)
        for name, (cfg_p, ckpt_p) in METHODS.items()
    }

    # 1. In-distribution (Style-A, 80): 20 unseen models x 4 sources = 80 pairs
    style_a_arr = np.load(STYLE_A_PATH, mmap_mode="r")
    style_a_cases = [
        (np.asarray(style_a_arr[idx, 0].T, dtype=np.float32).copy(), sx, SOURCE_Z, f"Style-A_{idx}_x{sx}")
        for idx in STYLE_A_INDICES
        for sx in OPENFWI_SOURCES_X
    ]

    # 2. In-distribution (FlatFault-A, 80): 20 unseen models x 4 sources = 80 pairs
    flatfault_a_arr = np.load(ROOT / "dataset/test/FlatFault-A.npy", mmap_mode="r")
    flatfault_a_cases = [
        (np.asarray(flatfault_a_arr[idx, 0].T, dtype=np.float32).copy(), sx, SOURCE_Z, f"FlatFault-A_{idx}_x{sx}")
        for idx in FLATFAULT_A_INDICES
        for sx in OPENFWI_SOURCES_X
    ]

    # 3. Out-of-distribution (Marmousi, 4): 1 model x 4 sources (21, 31, 41, 51) = 4 pairs
    marmousi_vel = np.load(ROOT / "dataset/test/Marmousi_vel_70x70.npy", allow_pickle=False).astype(np.float32)
    marmousi_cases = [
        (marmousi_vel, sx, SOURCE_Z, f"Marmousi_x{sx}")
        for sx in MARMOUSI_SOURCES_X
    ]

    results = {
        "protocol": {
            "prediction_window_steps": [HISTORY_STEPS, 49],
            "prediction_window_time_s": [0.06, 0.50],
            "receiver_z": RECEIVER_Z,
            "style_a_path": str(STYLE_A_PATH),
            "style_a_model_indices": list(STYLE_A_INDICES),
            "flatfault_a_model_indices": list(FLATFAULT_A_INDICES),
            "openfwi_sources_x": list(OPENFWI_SOURCES_X),
            "marmousi_sources_x": list(MARMOUSI_SOURCES_X),
            "std_ddof": 1,
        },
        "datasets": {},
    }

    for key, cases in (
        ("In-distribution (Style-A, 80)", style_a_cases),
        ("In-distribution (FlatFault-A, 80)", flatfault_a_cases),
        ("Out-of-distribution (Marmousi, 4)", marmousi_cases),
    ):
        print(f"Evaluating {key} ({len(cases)} samples)...", flush=True)
        results["datasets"][key] = _evaluate_cases(cases, models, mean, std, device)

    results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    OUTPUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== TABLE 1 SUMMARY (Mean ± Std) ===")
    for ds_name, ds in results["datasets"].items():
        print(f"\n[{ds_name}] N={ds['num_samples']}")
        for m in ("FNO", "AFNO", "PAFNO"):
            d = ds["methods"][m]
            print(
                f"  {m:5s} | WF RelL2: {d['wf_rel_l2']['mean']:.4f}±{d['wf_rel_l2']['std']:.4f} "
                f"| WF RMSE: {d['wf_rmse']['mean']:.4f}±{d['wf_rmse']['std']:.4f} "
                f"| Rec RelL2: {d['rec_rel_l2']['mean']:.4f}±{d['rec_rel_l2']['std']:.4f} "
                f"| Rec RMSE: {d['rec_rmse']['mean']:.4f}±{d['rec_rmse']['std']:.4f}"
            )


if __name__ == "__main__":
    main()
