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
if "/home/llp/data" not in sys.path:
    sys.path.insert(0, "/home/llp/data")

from generalization_common import (  # noqa: E402
    DISPLAY_NAMES,
    REFERENCE_GRID_SPACING,
    _load_case,
    _predict,
)
from seis import seis  # noqa: E402


# Case configuration (consistent with paper_plot/02_openfwi/03FlatFault-A.py)
DATA_PATH = ROOT / "dataset/test/FlatFault-A.npy"
SAMPLE_INDEX = 292
SOURCE_X = 41
SOURCE_Z = 2
RECEIVER_Z = 0  # Surface receiver array (depth = 0 m)
HISTORY_STEPS = 5
DT_SNAPSHOT = 0.01  # s (50 snapshots covering 0.01 s .. 0.50 s)

# Fixed colorbar limits for shot gathers and residuals
RECORD_VMIN = -2.0
RECORD_VMAX = 2.0

# Representative traces (grid indices, source at x=41 -> 410 m) for single-trace comparison
TRACE_INDICES = (15, 31, 55)

DATA_FILE = OUT_DIR / "FlatFault-A_seismic_record.npz"
METRICS_FILE = OUT_DIR / "FlatFault-A_seismic_record_metrics.json"
RECORD_FIG_STEM = OUT_DIR / "FlatFault-A_seismic_record"
TRACE_FIG_STEM = OUT_DIR / "FlatFault-A_single_trace"


def compute_or_load_records(force_recompute: bool = False) -> dict[str, np.ndarray]:
    if DATA_FILE.exists() and not force_recompute:
        with np.load(DATA_FILE) as data:
            return {key: data[key] for key in data.files}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    velocity, truth_wf = _load_case(
        DATA_PATH,
        source_x=SOURCE_X,
        source_z=SOURCE_Z,
        device=device,
        sample_index=SAMPLE_INDEX,
        marmousi_crop=None,
    )
    preds_wf = _predict(velocity, truth_wf, SOURCE_X, SOURCE_Z, device)

    payload = {
        "velocity": velocity,
        "truth_record": truth_wf[:, :, RECEIVER_Z].astype(np.float32),
        "FNO_record": preds_wf["FNO"][:, :, RECEIVER_Z].astype(np.float32),
        "AFNO_record": preds_wf["AFNO"][:, :, RECEIVER_Z].astype(np.float32),
        "PAFNO_record": preds_wf["PAFNO"][:, :, RECEIVER_Z].astype(np.float32),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(DATA_FILE, **payload)
    return payload


def compute_metrics(data: dict[str, np.ndarray]) -> dict:
    gt = data["truth_record"]
    gt_pred_window = gt[HISTORY_STEPS:]
    metrics = {
        "case": "FlatFault-A",
        "sample_index": SAMPLE_INDEX,
        "source_x": SOURCE_X,
        "source_z": SOURCE_Z,
        "receiver_z": RECEIVER_Z,
        "vmin": RECORD_VMIN,
        "vmax": RECORD_VMAX,
        "methods": {},
        "traces": {},
    }
    for name in ("FNO", "AFNO", "PAFNO"):
        pred = data[f"{name}_record"]
        res_all = gt - pred
        res_win = gt_pred_window - pred[HISTORY_STEPS:]
        rel_l2_all = float(np.linalg.norm(res_all) / np.linalg.norm(gt))
        rmse_all = float(np.sqrt(np.mean(res_all**2)))
        rel_l2_win = float(np.linalg.norm(res_win) / np.linalg.norm(gt_pred_window))
        rmse_win = float(np.sqrt(np.mean(res_win**2)))
        corr_win = float(
            np.corrcoef(gt_pred_window.ravel(), pred[HISTORY_STEPS:].ravel())[0, 1]
        )
        metrics["methods"][name] = {
            "rel_l2_all_50": rel_l2_all,
            "rmse_all_50": rmse_all,
            "rel_l2_pred_45": rel_l2_win,
            "rmse_pred_45": rmse_win,
            "pearson_corr_pred_45": corr_win,
            "max_abs_residual_pred_45": float(np.max(np.abs(res_win))),
        }

    for trace_idx in TRACE_INDICES:
        gt_tr = gt[HISTORY_STEPS:, trace_idx]
        tr_entry = {"x_m": float(trace_idx * REFERENCE_GRID_SPACING)}
        for name in ("FNO", "AFNO", "PAFNO"):
            pred_tr = data[f"{name}_record"][HISTORY_STEPS:, trace_idx]
            res_tr = gt_tr - pred_tr
            tr_entry[name] = {
                "rel_l2_pred_45": float(np.linalg.norm(res_tr) / np.linalg.norm(gt_tr)),
                "rmse_pred_45": float(np.sqrt(np.mean(res_tr**2))),
                "pearson_corr_pred_45": float(np.corrcoef(gt_tr, pred_tr)[0, 1]),
            }
        metrics["traces"][f"trace_{trace_idx}"] = tr_entry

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

    gt = data["truth_record"]
    nt, nx = gt.shape
    cmap = seis(2)
    extent = (
        0.0,
        nx * REFERENCE_GRID_SPACING,
        nt * DT_SNAPSHOT,
        DT_SNAPSHOT,
    )

    # Tall-narrow aspect ratio (~6:8 width:height per panel)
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
        (data["FNO_record"], DISPLAY_NAMES["FNO"]),
        (data["AFNO_record"], DISPLAY_NAMES["AFNO"]),
        (data["PAFNO_record"], DISPLAY_NAMES["PAFNO"]),
        (gt, "Ground Truth"),
    ]
    bottom_panels = [
        (gt - data["FNO_record"], "Ground Truth - FNO"),
        (gt - data["AFNO_record"], "Ground Truth - AFNO"),
        (gt - data["PAFNO_record"], "Ground Truth - PAFNO"),
        (None, None),  # (1, 3) intentionally left blank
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

    # Single shared colorbar aligned vertically with the two rows
    cbar = fig.colorbar(
        im,
        cax=cbar_ax,
        ticks=(RECORD_VMIN, 0.0, RECORD_VMAX),
    )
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

    fig.savefig(RECORD_FIG_STEM.with_suffix(".pdf"), dpi=1200, bbox_inches="tight")
    fig.savefig(RECORD_FIG_STEM.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def plot_single_traces(data: dict[str, np.ndarray]) -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 9,
            "axes.titleweight": "bold",
        }
    )

    gt = data["truth_record"]
    nt = gt.shape[0]
    time_axis = np.arange(1, nt + 1, dtype=np.float32) * DT_SNAPSHOT

    fig, axes = plt.subplots(
        len(TRACE_INDICES),
        1,
        figsize=(9.0, 6.2),
        sharex=True,
        gridspec_kw={"hspace": 0.34},
    )

    styles = {
        "Ground Truth": {"color": "black", "linestyle": "-", "linewidth": 1.6, "zorder": 4},
        "PAFNO": {"color": "#d62728", "linestyle": "--", "linewidth": 1.35, "zorder": 5},
        "AFNO": {"color": "#1f77b4", "linestyle": "-.", "linewidth": 1.25, "zorder": 3},
        "FNO": {"color": "#2ca02c", "linestyle": ":", "linewidth": 1.3, "zorder": 2},
    }

    for idx, (ax, tr) in enumerate(zip(axes, TRACE_INDICES)):
        x_m = int(tr * REFERENCE_GRID_SPACING)
        offset_m = abs(tr - SOURCE_X) * int(REFERENCE_GRID_SPACING)
        ax.axvspan(
            DT_SNAPSHOT,
            HISTORY_STEPS * DT_SNAPSHOT,
            color="#eeeeee",
            alpha=0.9,
            zorder=0,
            label="Initial history (5 steps)" if idx == 0 else None,
        )
        ax.plot(time_axis, gt[:, tr], label="Ground Truth", **styles["Ground Truth"])
        ax.plot(time_axis, data["FNO_record"][:, tr], label="FNO", **styles["FNO"])
        ax.plot(time_axis, data["AFNO_record"][:, tr], label="AFNO", **styles["AFNO"])
        ax.plot(time_axis, data["PAFNO_record"][:, tr], label="PAFNO", **styles["PAFNO"])

        ax.set_title(
            f"Receiver at x = {x_m} m (offset = {offset_m} m)",
            pad=5,
        )
        ax.text(
            -0.075,
            1.04,
            f"({chr(ord('a') + idx)})",
            transform=ax.transAxes,
            fontsize=11,
            fontweight="bold",
        )
        ax.set_ylabel("Amplitude", fontsize=9.5)
        ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.6)
        ax.tick_params(direction="out", length=3, width=0.8)
        for spine in ax.spines.values():
            spine.set_linewidth(0.8)

    axes[-1].set_xlabel("Time (s)", fontsize=10)
    axes[-1].set_xlim(DT_SNAPSHOT, nt * DT_SNAPSHOT)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=5,
        frameon=True,
        fontsize=8.5,
        columnspacing=1.0,
        handlelength=2.0,
    )
    fig.subplots_adjust(top=0.90)

    fig.savefig(TRACE_FIG_STEM.with_suffix(".pdf"), dpi=1200, bbox_inches="tight")
    fig.savefig(TRACE_FIG_STEM.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    data = compute_or_load_records(force_recompute=False)
    metrics = compute_metrics(data)
    plot_shot_gathers(data)
    plot_single_traces(data)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
