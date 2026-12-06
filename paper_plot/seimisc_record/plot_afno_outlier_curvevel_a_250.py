from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "paper_plot/02_openfwi") not in sys.path:
    sys.path.insert(0, str(ROOT / "paper_plot/02_openfwi"))

from generalization_common import (  # noqa: E402
    _plot as plot_wavefield_snapshot,
    _predict,
    _simulate_wavefield,
)

SAMPLE_INDEX = 250
SOURCE_X = 41
SOURCE_Z = 2
FRAME_INDEX = 49  # t = 0.50 s (peak AFNO autoregressive blow-up)

OUT_STEM = OUT_DIR / "CurveVel-A_idx250_sx41_t050_afno_outlier"
METRICS_FILE = OUT_DIR / "CurveVel-A_idx250_sx41_afno_outlier_metrics.json"


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arr = np.load(ROOT / "dataset/test/CurveVel-A.npy", mmap_mode="r")
    velocity = np.asarray(arr[SAMPLE_INDEX, 0].T, dtype=np.float32).copy()
    truth = _simulate_wavefield(velocity, SOURCE_X, SOURCE_Z, device)
    preds = _predict(velocity, truth, SOURCE_X, SOURCE_Z, device)

    plot_wavefield_snapshot(
        velocity=velocity,
        truth=truth,
        predictions=preds,
        source_x=SOURCE_X,
        source_z=SOURCE_Z,
        frame_index=FRAME_INDEX,
        velocity_title="CurveVel-A (idx=250) Velocity Model",
        output_stem=OUT_STEM,
    )

    gt_f = truth[FRAME_INDEX]
    gt_roll = truth[5:]
    gt_norms = np.linalg.norm(gt_roll.reshape(45, -1), axis=1)
    metrics = {
        "dataset": "dataset/test/CurveVel-A.npy",
        "sample_index": SAMPLE_INDEX,
        "source_x": SOURCE_X,
        "source_z": SOURCE_Z,
        "frame_index": FRAME_INDEX,
        "time_s": round((FRAME_INDEX + 1) * 0.01, 2),
        "velocity_min_m_s": float(velocity.min()),
        "velocity_max_m_s": float(velocity.max()),
        "methods": {},
    }
    for name in ("FNO", "AFNO", "PAFNO"):
        pf = preds[name][FRAME_INDEX]
        diff_f = gt_f - pf
        diff_r = (preds[name][5:] - gt_roll).reshape(45, -1)
        step_rel = np.linalg.norm(diff_r, axis=1) / gt_norms
        step_rmse = np.sqrt(np.mean(diff_r**2, axis=1))
        metrics["methods"][name] = {
            "t050_rel_l2": float(np.linalg.norm(diff_f) / np.linalg.norm(gt_f)),
            "t050_rmse": float(np.sqrt(np.mean(diff_f**2))),
            "t050_max_abs_val": float(np.max(np.abs(pf))),
            "rollout45_mean_rel_l2": float(np.mean(step_rel)),
            "rollout45_mean_rmse": float(np.mean(step_rmse)),
        }

    METRICS_FILE.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved: {OUT_STEM}.pdf and {OUT_STEM}.png")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
