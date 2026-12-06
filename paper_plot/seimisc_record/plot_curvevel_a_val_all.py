from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "paper_plot/02_openfwi") not in sys.path:
    sys.path.insert(0, str(ROOT / "paper_plot/02_openfwi"))
if str(ROOT / "paper_plot/06_openfwi_time") not in sys.path:
    sys.path.insert(0, str(ROOT / "paper_plot/06_openfwi_time"))
if "/home/llp/data" not in sys.path:
    sys.path.insert(0, "/home/llp/data")

from generalization_common import (  # noqa: E402
    DISPLAY_NAMES,
    REFERENCE_GRID_SPACING,
    _load_case,
    _plot as plot_wavefield_snapshot,
    _predict,
)
import plot_time_evolution as pte  # noqa: E402
from seis import seis  # noqa: E402


# Held-out validation sample from CurveVel-A (clean 3-layer curved model in runlog validation split)
MODEL_NAME = "CurveVel_A_169"
DATA_DIR = ROOT / "dataset/openfwi_dataset/openfwi_dataset/CurveVel_A" / MODEL_NAME
SOURCE_X = 31
SOURCE_Z = 2
FRAME_INDEX = 25  # t = 0.26 s
RECEIVER_Z = 0    # Surface receiver array (depth = 0 m)
HISTORY_STEPS = 5
DT_SNAPSHOT = 0.01

RECORD_VMIN = -2.0
RECORD_VMAX = 2.0
TRACE_INDICES = (15, 31, 55)

DATA_FILE = OUT_DIR / "CurveVel-A_val_data.npz"
METRICS_FILE = OUT_DIR / "CurveVel-A_val_metrics.json"
WAVEFIELD_STEM = OUT_DIR / "CurveVel-A_val_wavefield"
TIME_STEM = OUT_DIR / "CurveVel-A_val_time"
RECORD_STEM = OUT_DIR / "CurveVel-A_val_seismic_record"
TRACE_STEM = OUT_DIR / "CurveVel-A_val_single_trace"


def compute_or_load(force_recompute: bool = False) -> dict[str, np.ndarray]:
    if DATA_FILE.exists() and not force_recompute:
        with np.load(DATA_FILE) as data:
            return {k: data[k] for k in data.files}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    velocity, truth_wf = _load_case(
        DATA_DIR,
        source_x=SOURCE_X,
        source_z=SOURCE_Z,
        device=device,
        sample_index=0,
        marmousi_crop=None,
    )
    preds_wf = _predict(velocity, truth_wf, SOURCE_X, SOURCE_Z, device)

    payload = {
        "velocity": velocity.astype(np.float32),
        "truth_wf": truth_wf.astype(np.float32),
        "FNO_wf": preds_wf["FNO"].astype(np.float32),
        "AFNO_wf": preds_wf["AFNO"].astype(np.float32),
        "PAFNO_wf": preds_wf["PAFNO"].astype(np.float32),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(DATA_FILE, **payload)
    return payload


def compute_metrics(data: dict[str, np.ndarray]) -> dict:
    gt_wf = data["truth_wf"]
    gt_rec = gt_wf[:, :, RECEIVER_Z]
    metrics = {
        "case": MODEL_NAME,
        "split": "validation",
        "source_x": SOURCE_X,
        "source_z": SOURCE_Z,
        "receiver_z": RECEIVER_Z,
        "frame_index": FRAME_INDEX,
        "methods": {},
    }
    for name in ("FNO", "AFNO", "PAFNO"):
        p_wf = data[f"{name}_wf"]
        p_rec = p_wf[:, :, RECEIVER_Z]
        res_t25 = gt_wf[FRAME_INDEX] - p_wf[FRAME_INDEX]
        res_roll = gt_wf[HISTORY_STEPS:] - p_wf[HISTORY_STEPS:]
        res_rec = gt_rec[HISTORY_STEPS:] - p_rec[HISTORY_STEPS:]
        metrics["methods"][name] = {
            "snapshot_t026_rel_l2": float(np.linalg.norm(res_t25) / np.linalg.norm(gt_wf[FRAME_INDEX])),
            "snapshot_t026_rmse": float(np.sqrt(np.mean(res_t25**2))),
            "rollout_45_rel_l2": float(np.linalg.norm(res_roll) / np.linalg.norm(gt_wf[HISTORY_STEPS:])),
            "rollout_45_rmse": float(np.sqrt(np.mean(res_roll**2))),
            "record_45_rel_l2": float(np.linalg.norm(res_rec) / np.linalg.norm(gt_rec[HISTORY_STEPS:])),
            "record_45_rmse": float(np.sqrt(np.mean(res_rec**2))),
            "record_45_pearson": float(np.corrcoef(gt_rec[HISTORY_STEPS:].ravel(), p_rec[HISTORY_STEPS:].ravel())[0, 1]),
            "record_45_max_abs_res": float(np.max(np.abs(res_rec))),
        }

    METRICS_FILE.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def plot_shot_gathers(data: dict[str, np.ndarray]) -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 9,
            "axes.titleweight": "bold",
        }
    )

    gt = data["truth_wf"][:, :, RECEIVER_Z]
    fno = data["FNO_wf"][:, :, RECEIVER_Z]
    afno = data["AFNO_wf"][:, :, RECEIVER_Z]
    pafno = data["PAFNO_wf"][:, :, RECEIVER_Z]
    nt, nx = gt.shape
    cmap = seis(2)
    extent = (0.0, nx * REFERENCE_GRID_SPACING, nt * DT_SNAPSHOT, DT_SNAPSHOT)

    fig = plt.figure(figsize=(10.2, 6.8))
    grid = fig.add_gridspec(
        2,
        5,
        width_ratios=(1, 1, 1, 1, 0.045),
        wspace=0.26,
        hspace=0.26,
        left=0.065,
        right=0.935,
        bottom=0.075,
        top=0.935,
    )

    top_panels = [
        (fno, DISPLAY_NAMES["FNO"]),
        (afno, DISPLAY_NAMES["AFNO"]),
        (pafno, DISPLAY_NAMES["PAFNO"]),
        (gt, "Ground Truth"),
    ]
    bottom_panels = [
        (gt - fno, "Ground Truth - FNO"),
        (gt - afno, "Ground Truth - AFNO"),
        (gt - pafno, "Ground Truth - PAFNO"),
        (None, None),
    ]

    axes = [[fig.add_subplot(grid[r, c]) for c in range(4)] for r in range(2)]
    cbar_ax = fig.add_subplot(grid[:, 4])

    label_idx = 0
    im = None
    x_ticks = (0, 200, 400, 600)
    t_ticks = (0.1, 0.2, 0.3, 0.4, 0.5)

    for row, panels in enumerate((top_panels, bottom_panels)):
        for col, (field, title) in enumerate(panels):
            ax = axes[row][col]
            if field is None:
                ax.axis("off")
                continue

            im = ax.imshow(
                field,
                cmap=cmap,
                vmin=RECORD_VMIN,
                vmax=RECORD_VMAX,
                extent=extent,
                aspect="auto",
                interpolation="bilinear",
            )
            ax.set_box_aspect(8.0 / 6.0)
            ax.set_title(title, pad=6)
            ax.text(
                -0.14,
                1.03,
                f"({chr(ord('a') + label_idx)})",
                transform=ax.transAxes,
                fontsize=11,
                fontweight="bold",
            )
            label_idx += 1

            ax.set_xlim(0.0, nx * REFERENCE_GRID_SPACING)
            ax.set_ylim(nt * DT_SNAPSHOT, DT_SNAPSHOT)
            ax.set_xticks(x_ticks)
            ax.set_yticks(t_ticks)
            ax.tick_params(direction="out", length=3, width=0.8)
            for spine in ax.spines.values():
                spine.set_linewidth(0.8)

            if row == 1 or (row == 0 and col == 3):
                ax.set_xlabel("Distance (m)", fontsize=9.5)
            if col == 0:
                ax.set_ylabel("Time (s)", fontsize=9.5)

    cbar = fig.colorbar(im, cax=cbar_ax, ticks=(RECORD_VMIN, 0.0, RECORD_VMAX))
    cbar.set_label("Amplitude", fontsize=11, fontweight="bold")

    fig.canvas.draw()
    top_right_pos = axes[0][3].get_position()
    bot_right_pos = axes[1][3].get_position()
    cbar_ax.set_position(
        (
            top_right_pos.x1 + 0.012,
            bot_right_pos.y0,
            0.014,
            top_right_pos.y1 - bot_right_pos.y0,
        )
    )

    fig.savefig(RECORD_STEM.with_suffix(".pdf"), dpi=1200, bbox_inches="tight")
    fig.savefig(RECORD_STEM.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def plot_time_evolution(data: dict[str, np.ndarray]) -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 9,
            "axes.titleweight": "bold",
        }
    )
    orig_output_dir = pte.OUTPUT_DIR
    try:
        pte.OUTPUT_DIR = OUT_DIR
        pdf_path, png_path = pte.plot_time_domain(
            case_name="CurveVel-A_val",
            velocity=data["velocity"],
            truth=data["truth_wf"],
            predictions={"AFNO": data["AFNO_wf"], "PAFNO": data["PAFNO_wf"]},
        )
        # plot_time_domain writes <case_name>_time.pdf / .png
        assert pdf_path == TIME_STEM.with_suffix(".pdf")
        assert png_path == TIME_STEM.with_suffix(".png")
    finally:
        pte.OUTPUT_DIR = orig_output_dir


def main() -> None:
    data = compute_or_load(force_recompute=False)
    metrics = compute_metrics(data)

    # 1. Snapshot figure (matches Figure 7 style)
    plot_wavefield_snapshot(
        velocity=data["velocity"],
        truth=data["truth_wf"],
        predictions={
            "FNO": data["FNO_wf"],
            "AFNO": data["AFNO_wf"],
            "PAFNO": data["PAFNO_wf"],
        },
        source_x=SOURCE_X,
        source_z=SOURCE_Z,
        frame_index=FRAME_INDEX,
        velocity_title="CurveVel-A Velocity Model",
        output_stem=WAVEFIELD_STEM,
    )

    # 2. Time evolution figure (matches Figure 8 style)
    plot_time_evolution(data)

    # 3. Synthetic surface shot gathers (matches Figure 9 aligned style)
    plot_shot_gathers(data)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
