"""Generate an independent 2x4 autoregressive RMSE paper figure."""

from __future__ import annotations

import csv
import gc
import json

from matplotlib.colorbar import ColorbarBase
from matplotlib.colors import ListedColormap, Normalize
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import torch

from autoregressive_common import (
    COLORS,
    DISPLAY_NAMES,
    METHODS,
    OPENFWI_CASE_SPECS,
    OOD_CASE_SPECS,
    OUTPUT_DIR,
    ROOT,
    _case_title,
    _load_model,
    load_ood_case,
    load_openfwi_case,
    prepare_velocity_datasets,
)


RESOLUTION = 70
METHOD_NAMES = ("AFNO", "PAFNO")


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


@torch.inference_mode()
def evaluate_rmse_rollout(
    velocity: np.ndarray,
    truth: np.ndarray,
    device: torch.device,
) -> tuple[dict[str, np.ndarray], int, float]:
    """Return physical-space RMSE for every autoregressively predicted frame."""
    with np.load(ROOT / "checkpoint/openfwi/normalization.npz") as stats:
        mean, std = float(stats["w_mean"]), float(stats["w_std"])
    normalized = ((truth - mean) / std).astype(np.float32)
    curves: dict[str, np.ndarray] = {}
    shared_history_steps: int | None = None
    shared_dt: float | None = None

    for name in METHOD_NAMES:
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
            values[frame_index] = float(np.sqrt(np.mean(residual**2)))
            history = torch.cat((history[..., 1:], prediction), dim=-1)
        curves[name] = values

        del model, history, velocity_input, prediction
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    assert shared_history_steps is not None and shared_dt is not None
    return curves, shared_history_steps, shared_dt


def collect_curves() -> tuple[dict, dict]:
    prepare_velocity_datasets()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    suites = (
        ("openfwi", OPENFWI_CASE_SPECS, load_openfwi_case),
        ("ood", OOD_CASE_SPECS, load_ood_case),
    )
    panels: dict[tuple[str, str], dict] = {}
    metrics: dict[str, dict] = {"openfwi": {}, "ood": {}}

    for suite, case_specs, loader in suites:
        for case_name in case_specs:
            print(f"collecting RMSE suite={suite}; case={case_name}")
            velocity, truth, _, _, metadata = loader(case_name, RESOLUTION, device)
            curves, history_steps, dt = evaluate_rmse_rollout(
                velocity, truth, device
            )
            frame_indices = np.arange(history_steps, len(truth))
            times = (np.arange(len(truth)) + 1) * dt
            panels[(suite, case_name)] = {
                "frame_indices": frame_indices,
                "times": times[history_steps:],
                "AFNO": curves["AFNO"][history_steps:],
                "PAFNO": curves["PAFNO"][history_steps:],
            }
            metrics[suite][case_name] = {
                **metadata,
                "grid_shape": [RESOLUTION, RESOLUTION],
                "grid_spacing_m": 10.0,
                "source_amplitude_scale": 1.0,
                "history_steps": history_steps,
                "autoregressive_steps": len(truth) - history_steps,
                "time_start_s": float(times[history_steps]),
                "time_end_s": float(times[-1]),
                "methods": {
                    name: {
                        "mean_rmse": float(np.nanmean(values[history_steps:])),
                        "max_rmse": float(np.nanmax(values[history_steps:])),
                        "final_rmse": float(values[-1]),
                    }
                    for name, values in curves.items()
                },
            }
            for name in METHOD_NAMES:
                summary = metrics[suite][case_name]["methods"][name]
                print(
                    f"{name}: mean={summary['mean_rmse']:.6e}, "
                    f"max={summary['max_rmse']:.6e}, "
                    f"final={summary['final_rmse']:.6e}"
                )
            del velocity, truth, curves
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return panels, metrics


def save_data(panels: dict, metrics: dict) -> None:
    csv_path = OUTPUT_DIR / "autoregressive_rmse.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            (
                "suite",
                "case",
                "frame_index",
                "time_s",
                "afno_rmse",
                "pafno_rmse",
            )
        )
        for suite, cases in metrics.items():
            for case_name in cases:
                panel = panels[(suite, case_name)]
                for frame_index, time_s, afno, ours in zip(
                    panel["frame_indices"],
                    panel["times"],
                    panel["AFNO"],
                    panel["PAFNO"],
                ):
                    writer.writerow(
                        (suite, case_name, frame_index, time_s, afno, ours)
                    )

    metrics_path = OUTPUT_DIR / "autoregressive_rmse_metrics.json"
    temporary_path = metrics_path.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary_path.replace(metrics_path)
    print(f"saved: {csv_path}")
    print(f"saved: {metrics_path}")


def plot_curves(panels: dict) -> None:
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
    suite_rows = (("openfwi", OPENFWI_CASE_SPECS), ("ood", OOD_CASE_SPECS))

    for row, (suite, case_specs) in enumerate(suite_rows):
        for col, case_name in enumerate(case_specs):
            ax = axes[row][col]
            panel = panels[(suite, case_name)]
            for name in METHOD_NAMES:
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
            span = max(panel_max - panel_min, 1.0e-8)
            ax.set_ylim(max(0.0, panel_min - 0.08 * span), panel_max + 0.08 * span)
            ax.set_xlim(panel["times"][0], panel["times"][-1])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.set_title(_case_title(suite, case_name), pad=6)
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("RMSE")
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

    for y_position, label in ((0.72, "OpenFWI"), (0.29, "OOD")):
        fig.text(
            0.018,
            y_position,
            label,
            rotation=90,
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
        )

    output_stem = OUTPUT_DIR / "autoregressive_rmse"
    fig.savefig(output_stem.with_suffix(".pdf"), dpi=1200, bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".png"), dpi=1200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {output_stem.with_suffix('.pdf')}")
    print(f"saved: {output_stem.with_suffix('.png')}")


def main() -> None:
    panels, metrics = collect_curves()
    save_data(panels, metrics)
    plot_curves(panels)


if __name__ == "__main__":
    main()
