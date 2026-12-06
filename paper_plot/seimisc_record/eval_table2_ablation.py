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

from generalization_common import _load_model, _simulate_wavefield  # noqa: E402


HISTORY_STEPS = 5
RECEIVER_Z = 0
OPENFWI_SOURCES_X = (21, 31, 41, 51)
MARMOUSI_SOURCES_X = (21, 31, 41, 51)
SOURCE_Z = 2
STYLE_A_PATH = ROOT / "dataset/test/Style-A.npy"
STYLE_A_INDICES = tuple(range(0, 500, 25))      # 20 unseen models x 4 sources = 80 pairs
FLATFAULT_A_INDICES = tuple(range(0, 500, 25))  # 20 unseen models x 4 sources = 80 pairs

ABLATION_METHODS = {
    "AFNO": ("configs/openfwi/AFNO.yaml", "checkpoint/openfwi/AFNO/model_best.pth"),
    "Fixed_K1": ("configs/openfwi/a100_ablation/fixed_k1.yaml", "checkpoint/openfwi/a100_ablation/fixed_k1/model_best.pth"),
    "Fixed_K2": ("configs/openfwi/a100_ablation/fixed_k2.yaml", "checkpoint/openfwi/a100_ablation/fixed_k2/model_best.pth"),
    "Fixed_K5": ("configs/openfwi/a100_ablation/fixed_k5.yaml", "checkpoint/openfwi/a100_ablation/fixed_k5/model_best.pth"),
    "Uniform_K10": ("configs/openfwi/a100_ablation/uniform_k10.yaml", "checkpoint/openfwi/a100_ablation/uniform_k10/model_best.pth"),
    "PAFNO_HPC": ("configs/openfwi/a100_ablation/pafno.yaml", "checkpoint/openfwi/a100_ablation/pafno/model_best.pth"),
    "PAFNO_orig": ("configs/openfwi/PAFNO.yaml", "checkpoint/openfwi/PAFNO/model_best.pth"),
}

OUTPUT_JSON = OUT_DIR / "table2_ablation_metrics.json"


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
            "rec_rel_l2": [],
            "rec_rmse": [],
        }
        for name in models.keys()
    }

    with torch.inference_mode():
        for velocity, sx, sz, _label in cases:
            truth = _simulate_wavefield(velocity, sx, sz, device)
            norm_wf = ((truth - mean) / std).astype(np.float32)

            gt_wf = truth[HISTORY_STEPS:]
            gt_rec = gt_wf[:, :, RECEIVER_Z]
            gt_wf_norms = np.linalg.norm(gt_wf.reshape(gt_wf.shape[0], -1), axis=1)
            gt_rec_norm = float(np.linalg.norm(gt_rec))

            for name, (model, cfg) in models.items():
                v_in = torch.from_numpy(
                    (velocity / float(cfg.data.velocity_scale)).astype(np.float32)
                ).to(device)[None, ..., None]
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
                step_rmse = np.sqrt(np.mean(diff_wf_flat**2, axis=1))

                diff_rec = p_rec - gt_rec
                rec_rel_l2 = float(np.linalg.norm(diff_rec) / gt_rec_norm)
                rec_rmse = float(np.sqrt(np.mean(diff_rec**2)))

                per_method[name]["wf_rel_l2"].append(float(np.mean(step_rel_l2)))
                per_method[name]["wf_rmse"].append(float(np.mean(step_rmse)))
                per_method[name]["rec_rel_l2"].append(rec_rel_l2)
                per_method[name]["rec_rmse"].append(rec_rmse)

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
        for name, (cfg_p, ckpt_p) in ABLATION_METHODS.items()
    }

    style_a_arr = np.load(STYLE_A_PATH, mmap_mode="r")
    style_a_cases = [
        (np.asarray(style_a_arr[idx, 0].T, dtype=np.float32).copy(), sx, SOURCE_Z, f"Style-A_{idx}_x{sx}")
        for idx in STYLE_A_INDICES
        for sx in OPENFWI_SOURCES_X
    ]

    flatfault_a_arr = np.load(ROOT / "dataset/test/FlatFault-A.npy", mmap_mode="r")
    flatfault_a_cases = [
        (np.asarray(flatfault_a_arr[idx, 0].T, dtype=np.float32).copy(), sx, SOURCE_Z, f"FlatFault-A_{idx}_x{sx}")
        for idx in FLATFAULT_A_INDICES
        for sx in OPENFWI_SOURCES_X
    ]

    marmousi_vel = np.load(ROOT / "dataset/test/Marmousi_vel_70x70.npy", allow_pickle=False).astype(np.float32)
    marmousi_cases = [
        (marmousi_vel, sx, SOURCE_Z, f"Marmousi_x{sx}")
        for sx in MARMOUSI_SOURCES_X
    ]

    results = {
        "protocol": {
            "prediction_window_steps": [HISTORY_STEPS, 49],
            "receiver_z": RECEIVER_Z,
            "std_ddof": 1,
        },
        "datasets": {},
    }

    for key, cases in (
        ("In-distribution (Style-A, 80)", style_a_cases),
        ("In-distribution (FlatFault-A, 80)", flatfault_a_cases),
        ("Out-of-distribution (Marmousi subregion, 4)", marmousi_cases),
    ):
        print(f"Evaluating {key} ({len(cases)} samples)...", flush=True)
        results["datasets"][key] = _evaluate_cases(cases, models, mean, std, device)

    results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    OUTPUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== TABLE 2 ABLATION SUMMARY (Mean ± Std) ===")
    for ds_name, ds in results["datasets"].items():
        print(f"\n[{ds_name}] N={ds['num_samples']}")
        for m in models.keys():
            d = ds["methods"][m]
            print(
                f"  {m:11s} | WF RelL2: {d['wf_rel_l2']['mean']:.4f}±{d['wf_rel_l2']['std']:.4f} "
                f"| WF RMSE: {d['wf_rmse']['mean']:.4f}±{d['wf_rmse']['std']:.4f} "
                f"| Rec RelL2: {d['rec_rel_l2']['mean']:.4f}±{d['rec_rel_l2']['std']:.4f} "
                f"| Rec RMSE: {d['rec_rmse']['mean']:.4f}±{d['rec_rmse']['std']:.4f}"
            )


if __name__ == "__main__":
    main()
