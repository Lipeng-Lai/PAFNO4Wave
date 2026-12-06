"""Compute and plot autoregressive Rel L2 curves for the paper datasets."""

from __future__ import annotations

import csv
import gc
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.colorbar import ColorbarBase
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.ticker import MaxNLocator
import numpy as np
import torch


OUTPUT_DIR = Path(__file__).resolve().parent
PAPER_PLOT_DIR = OUTPUT_DIR.parent
ROOT = PAPER_PLOT_DIR.parent
OPENFWI_DIR = PAPER_PLOT_DIR / "02_openfwi"
OOD_DIR = PAPER_PLOT_DIR / "03_OOD"
for module_dir in (PAPER_PLOT_DIR, OPENFWI_DIR, OOD_DIR):
    if str(module_dir) not in sys.path:
        sys.path.insert(0, str(module_dir))

from forward_evaluation_common import resize_velocity  # noqa: E402
from generalization_common import (  # noqa: E402
    METHODS,
    _load_model,
    _simulate_wavefield,
)
from ood_common import (  # noqa: E402
    CASE_SPECS as ALL_OOD_CASE_SPECS,
    PAPER_CASE_NAMES,
    prepare_velocity_datasets,
)


RESOLUTIONS = (70, 140)
FRAME_COUNT = 50
COLORS = {"AFNO": "#E69F00", "PAFNO": "#009E73"}
DISPLAY_NAMES = {"AFNO": "AFNO", "PAFNO": "PAFNO"}


def _add_method_colorbar(fig: plt.Figure, method: str, y_center: float) -> None:
    """Add a vertical single-color method key at the right edge of a row."""
    axis = fig.add_axes([0.925, y_center - 0.105, 0.006, 0.21])
    colorbar = ColorbarBase(
        axis,
        cmap=ListedColormap([COLORS[method]]),
        norm=Normalize(vmin=0.0, vmax=1.0),
        orientation="vertical",
        ticks=[0.5],
    )
    colorbar.ax.set_yticklabels([DISPLAY_NAMES[method]])
    colorbar.ax.tick_params(length=0, pad=4, labelsize=9)
    colorbar.outline.set_visible(False)
OPENFWI_CASE_SPECS = {
    "01CurveVel-A": {
        "title": "CurveVel-A",
        "data_path": ROOT / "dataset/test/CurveVel-A.npy",
        "sample_index": 493,
        "source_70": (21, 2),
    },
    "02FlatFault-B": {
        "title": "FlatFault-B",
        "data_path": ROOT / "dataset/test/FlatFault-B.npy",
        "sample_index": 399,
        "source_70": (31, 2),
    },
    "03FlatFault-A": {
        "title": "FlatFault-A",
        "data_path": ROOT / "dataset/test/FlatFault-A.npy",
        "sample_index": 292,
        "source_70": (41, 2),
    },
    "04CurveVel-B": {
        "title": "CurveVel-B",
        "data_path": ROOT / "dataset/test/CurveVel-B.npy",
        "sample_index": 486,
        "source_70": (51, 2),
    },
}
OOD_CASE_SPECS = {
    case_name: ALL_OOD_CASE_SPECS[case_name]
    for case_name in PAPER_CASE_NAMES
}


def _scaled_source(source_70: tuple[int, int], resolution: int) -> tuple[int, int]:
    scale = resolution / 70
    return tuple(int(round(coordinate * scale)) for coordinate in source_70)


def _simulate(
    velocity: np.ndarray,
    source_x: int,
    source_z: int,
    resolution: int,
    device: torch.device,
) -> np.ndarray:
    return _simulate_wavefield(
        velocity,
        source_x,
        source_z,
        device,
        frame_count=FRAME_COUNT,
        grid_spacing=700.0 / resolution,
    )


def load_openfwi_case(
    case_name: str,
    resolution: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, int, int, dict]:
    spec = OPENFWI_CASE_SPECS[case_name]
    data = np.load(spec["data_path"], mmap_mode="r", allow_pickle=False)
    if data.ndim != 4 or data.shape[1:] != (1, 70, 70):
        raise ValueError(f"Unexpected OpenFWI shape: {data.shape}")
    velocity_70 = np.asarray(
        data[spec["sample_index"], 0].T, dtype=np.float32
    ).copy()
    velocity = (
        velocity_70
        if resolution == 70
        else resize_velocity(velocity_70, resolution, mode="bilinear")
    )
    source_x, source_z = _scaled_source(spec["source_70"], resolution)
    truth = _simulate(velocity, source_x, source_z, resolution, device)
    metadata = {
        "title": spec["title"],
        "data_path": str(spec["data_path"]),
        "sample_index": spec["sample_index"],
        "source": {"x": source_x, "z": source_z},
    }
    return velocity, truth, source_x, source_z, metadata


def load_ood_case(
    case_name: str,
    resolution: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, int, int, dict]:
    spec = OOD_CASE_SPECS[case_name]
    velocity_path = spec[f"path_{resolution}"]
    velocity = np.load(velocity_path, allow_pickle=False).astype(np.float32)
    source_x, source_z = _scaled_source(spec["source_70"], resolution)
    truth = _simulate(velocity, source_x, source_z, resolution, device)
    metadata = {
        "title": spec["velocity_title"].removesuffix(" Velocity Model"),
        "data_path": str(velocity_path),
        "sample_index": None,
        "source": {"x": source_x, "z": source_z},
    }
    return velocity, truth, source_x, source_z, metadata


@torch.inference_mode()
def evaluate_rollout(
    velocity: np.ndarray,
    truth: np.ndarray,
    device: torch.device,
) -> tuple[dict[str, np.ndarray], int, float]:
    """Evaluate pure autoregressive rollouts for AFNO and PAFNO."""
    with np.load(ROOT / "checkpoint/openfwi/normalization.npz") as stats:
        mean, std = float(stats["w_mean"]), float(stats["w_std"])
    normalized = ((truth - mean) / std).astype(np.float32)
    curves: dict[str, np.ndarray] = {}
    shared_history_steps: int | None = None
    shared_dt: float | None = None

    for name in ("AFNO", "PAFNO"):
        model, config = _load_model(*METHODS[name], device)
        history_steps = int(config.data.history_steps)
        dt = float(config.data.dt)
        if shared_history_steps is None:
            shared_history_steps, shared_dt = history_steps, dt
        elif (history_steps, dt) != (shared_history_steps, shared_dt):
            raise ValueError("AFNO and PAFNO temporal configurations differ")

        history = torch.from_numpy(
            normalized[:history_steps].transpose(1, 2, 0)
        ).to(device)[None]
        velocity_input = torch.from_numpy(
            (velocity / float(config.data.velocity_scale)).astype(np.float32)
        ).to(device)[None, ..., None]
        values = np.full(len(truth), np.nan, dtype=np.float64)
        for frame_index in range(history_steps, len(truth)):
            prediction = model(torch.cat((velocity_input, history), dim=-1))
            prediction_physical = prediction[0, ..., 0].cpu().numpy() * std + mean
            residual = (
                truth[frame_index].astype(np.float64)
                - prediction_physical.astype(np.float64)
            )
            values[frame_index] = np.linalg.norm(residual) / max(
                np.linalg.norm(truth[frame_index].astype(np.float64)), 1.0e-12
            )
            history = torch.cat((history[..., 1:], prediction), dim=-1)
        curves[name] = values

        del model, history, velocity_input, prediction
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    assert shared_history_steps is not None and shared_dt is not None
    return curves, shared_history_steps, shared_dt


def collect_suite(suite: str) -> tuple[dict, dict]:
    if suite not in ("openfwi", "ood"):
        raise ValueError(f"Unknown suite: {suite}")
    if suite == "ood":
        prepare_velocity_datasets()
        case_specs = OOD_CASE_SPECS
        loader = load_ood_case
    else:
        case_specs = OPENFWI_CASE_SPECS
        loader = load_openfwi_case

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    curves_by_panel: dict[tuple[int, str], dict] = {}
    metrics: dict[str, dict] = {}
    for resolution in RESOLUTIONS:
        resolution_key = f"{resolution}x{resolution}"
        metrics[resolution_key] = {}
        for case_name in case_specs:
            print(f"collecting suite={suite}; resolution={resolution}; case={case_name}")
            velocity, truth, source_x, source_z, metadata = loader(
                case_name, resolution, device
            )
            curves, history_steps, dt = evaluate_rollout(velocity, truth, device)
            times = (np.arange(len(truth)) + 1) * dt
            predicted = slice(history_steps, None)
            curves_by_panel[(resolution, case_name)] = {
                "title": metadata["title"],
                "times": times[predicted],
                "AFNO": curves["AFNO"][predicted],
                "PAFNO": curves["PAFNO"][predicted],
                "history_steps": history_steps,
                "source": metadata["source"],
            }
            metrics[resolution_key][case_name] = {
                **metadata,
                "grid_shape": [resolution, resolution],
                "grid_spacing_m": 700.0 / resolution,
                "source_amplitude_scale": (10.0 / (700.0 / resolution)) ** 2,
                "history_steps": history_steps,
                "autoregressive_steps": len(truth) - history_steps,
                "time_start_s": float(times[history_steps]),
                "time_end_s": float(times[-1]),
                "methods": {
                    name: {
                        "mean_rel_l2": float(np.nanmean(values[predicted])),
                        "max_rel_l2": float(np.nanmax(values[predicted])),
                        "final_rel_l2": float(values[-1]),
                    }
                    for name, values in curves.items()
                },
            }
            for name, values in curves.items():
                print(
                    f"{name}: mean={np.nanmean(values[predicted]):.6f}, "
                    f"max={np.nanmax(values[predicted]):.6f}, "
                    f"final={values[-1]:.6f}"
                )
            del velocity, truth, curves
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return curves_by_panel, metrics


def save_curves(suite: str, curves_by_panel: dict, metrics: dict) -> None:
    csv_path = OUTPUT_DIR / f"{suite}_autoregressive_rel_l2.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            (
                "resolution",
                "case",
                "frame_offset",
                "time_s",
                "afno_rel_l2",
                "pafno_rel_l2",
            )
        )
        for resolution in RESOLUTIONS:
            for case_name in metrics[f"{resolution}x{resolution}"]:
                panel = curves_by_panel[(resolution, case_name)]
                for offset, (time_s, afno, ours) in enumerate(
                    zip(panel["times"], panel["AFNO"], panel["PAFNO"])
                ):
                    writer.writerow((resolution, case_name, offset, time_s, afno, ours))

    metrics_path = OUTPUT_DIR / f"{suite}_autoregressive_metrics.json"
    temporary_path = metrics_path.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary_path.replace(metrics_path)
    print(f"saved: {csv_path}")
    print(f"saved: {metrics_path}")


def plot_suite(suite: str, curves_by_panel: dict, metrics: dict) -> None:
    case_names = tuple(metrics["70x70"])
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 11,
            "axes.labelweight": "bold",
            "axes.titleweight": "bold",
        }
    )
    fig, axes = plt.subplots(
        2,
        4,
        figsize=(12.2, 6.1),
        sharex=True,
        sharey=True,
    )
    all_values = [
        panel[name]
        for panel in curves_by_panel.values()
        for name in ("AFNO", "PAFNO")
    ]
    y_max = max(float(np.nanmax(values)) for values in all_values) * 1.06

    for row, resolution in enumerate(RESOLUTIONS):
        for col, case_name in enumerate(case_names):
            ax = axes[row, col]
            panel = curves_by_panel[(resolution, case_name)]
            for name in ("AFNO", "PAFNO"):
                ax.plot(
                    panel["times"],
                    panel[name],
                    color=COLORS[name],
                    linewidth=2.0,
                    label=DISPLAY_NAMES[name],
                )
            if row == 0:
                ax.set_title(panel["title"], pad=7)
            ax.set_xlim(panel["times"][0], panel["times"][-1])
            ax.set_ylim(0, y_max)
            ax.grid(True, linestyle="--", alpha=0.30)
            ax.tick_params(direction="out", length=3, width=0.8)
            for spine in ax.spines.values():
                spine.set_linewidth(0.8)
            panel_index = row * len(case_names) + col
            ax.text(
                -0.15,
                1.06,
                f"({chr(ord('a') + panel_index)})",
                transform=ax.transAxes,
                fontsize=13,
                fontweight="bold",
            )

    fig.supxlabel("Time (s)", fontsize=13, fontweight="bold", y=0.02)
    fig.supylabel("Rel L2", fontsize=13, fontweight="bold", x=0.012)
    fig.text(
        0.045,
        0.70,
        "70 x 70",
        rotation=90,
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
    )
    fig.text(
        0.045,
        0.28,
        "140 x 140",
        rotation=90,
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
    )
    _add_method_colorbar(fig, "AFNO", 0.70)
    _add_method_colorbar(fig, "PAFNO", 0.28)
    fig.subplots_adjust(
        left=0.085,
        right=0.90,
        bottom=0.10,
        top=0.90,
        wspace=0.18,
        hspace=0.22,
    )

    output_stem = OUTPUT_DIR / f"{suite}_autoregressive_rel_l2"
    fig.savefig(output_stem.with_suffix(".pdf"), dpi=1200, bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".png"), dpi=1200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {output_stem.with_suffix('.pdf')}")
    print(f"saved: {output_stem.with_suffix('.png')}")


def run_suite(suite: str) -> None:
    curves, metrics = collect_suite(suite)
    save_curves(suite, curves, metrics)
    plot_suite(suite, curves, metrics)


def _load_saved_70_curves(suite: str) -> dict[str, dict]:
    if suite == "openfwi":
        case_specs = OPENFWI_CASE_SPECS
    elif suite == "ood":
        case_specs = OOD_CASE_SPECS
    else:
        raise ValueError(f"Unknown suite: {suite}")

    curves = {
        case_name: {"times": [], "AFNO": [], "PAFNO": []}
        for case_name in case_specs
    }
    csv_path = OUTPUT_DIR / f"{suite}_autoregressive_rel_l2.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Missing {csv_path}; run `python run_all.py --suite {suite}` first"
        )
    with csv_path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if int(row["resolution"]) != 70:
                continue
            case_name = row["case"]
            if case_name not in curves:
                continue
            curves[case_name]["times"].append(float(row["time_s"]))
            curves[case_name]["AFNO"].append(float(row["afno_rel_l2"]))
            curves[case_name]["PAFNO"].append(float(row["pafno_rel_l2"]))

    for case_name, values in curves.items():
        if not values["times"]:
            raise ValueError(f"No 70x70 curve found for {suite}/{case_name}")
        for key in ("times", "AFNO", "PAFNO"):
            values[key] = np.asarray(values[key], dtype=np.float64)
    return curves


def _case_title(suite: str, case_name: str) -> str:
    if suite == "openfwi":
        return OPENFWI_CASE_SPECS[case_name]["title"]
    return OOD_CASE_SPECS[case_name]["velocity_title"].removesuffix(
        " Velocity Model"
    )


def plot_combined_70() -> None:
    """Plot the OpenFWI and OOD 70x70 curves in one 2x4 figure."""
    suite_rows = (
        ("openfwi", _load_saved_70_curves("openfwi")),
        ("ood", _load_saved_70_curves("ood")),
    )
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 10,
            "axes.labelweight": "bold",
            "axes.titleweight": "bold",
        }
    )
    fig = plt.figure(figsize=(12.2, 6.1))
    grid = fig.add_gridspec(
        2,
        4,
        left=0.075,
        right=0.90,
        bottom=0.105,
        top=0.94,
        wspace=0.38,
        hspace=0.38,
    )
    axes = [[fig.add_subplot(grid[row, col]) for col in range(4)] for row in range(2)]

    for row, (suite, curves) in enumerate(suite_rows):
        for col, (case_name, panel) in enumerate(curves.items()):
            ax = axes[row][col]
            for name in ("AFNO", "PAFNO"):
                ax.plot(
                    panel["times"],
                    panel[name],
                    color=COLORS[name],
                    linewidth=2.0,
                    label=DISPLAY_NAMES[name],
                )

            panel_min = min(
                float(np.min(panel["AFNO"])), float(np.min(panel["PAFNO"]))
            )
            panel_max = max(
                float(np.max(panel["AFNO"])), float(np.max(panel["PAFNO"]))
            )
            span = max(panel_max - panel_min, 1.0e-3)
            lower = max(0.0, panel_min - 0.08 * span)
            upper = panel_max + 0.08 * span
            ax.set_ylim(lower, upper)
            ax.set_xlim(panel["times"][0], panel["times"][-1])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.set_title(_case_title(suite, case_name), pad=6)
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Rel L2")
            ax.grid(True, linestyle="--", alpha=0.30)
            ax.tick_params(direction="out", length=3, width=0.8)
            for spine in ax.spines.values():
                spine.set_linewidth(0.8)
            panel_index = row * 4 + col
            ax.text(
                -0.20,
                1.06,
                f"({chr(ord('a') + panel_index)})",
                transform=ax.transAxes,
                fontsize=12,
                fontweight="bold",
            )

    _add_method_colorbar(fig, "AFNO", 0.72)
    _add_method_colorbar(fig, "PAFNO", 0.28)

    fig.text(
        0.018,
        0.72,
        "OpenFWI",
        rotation=90,
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
    )
    fig.text(
        0.018,
        0.29,
        "OOD",
        rotation=90,
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
    )

    output_stem = OUTPUT_DIR / "autoregressive_rel_l2"
    fig.savefig(output_stem.with_suffix(".pdf"), dpi=1200, bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".png"), dpi=1200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {output_stem.with_suffix('.pdf')}")
    print(f"saved: {output_stem.with_suffix('.png')}")


__all__ = ["DISPLAY_NAMES", "plot_combined_70", "run_suite"]
