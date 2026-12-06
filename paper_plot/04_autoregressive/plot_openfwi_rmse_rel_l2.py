"""Plot OpenFWI autoregressive RMSE and relative L2 curves in a 2x4 figure."""

from __future__ import annotations

import csv
from pathlib import Path

from matplotlib.colorbar import ColorbarBase
from matplotlib.colors import ListedColormap, Normalize
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

OUTPUT_DIR = Path(__file__).resolve().parent
COLORS = {"AFNO": "#E69F00", "PAFNO": "#009E73"}
DISPLAY_NAMES = {"AFNO": "AFNO", "PAFNO": "PAFNO"}
OPENFWI_CASE_SPECS = {
    "01CurveVel-A": {"title": "CurveVel-A"},
    "02FlatFault-B": {"title": "FlatFault-B"},
    "03FlatFault-A": {"title": "FlatFault-A"},
    "04CurveVel-B": {"title": "CurveVel-B"},
}
METHODS = ("AFNO", "PAFNO")
RMSE_CSV = OUTPUT_DIR / "autoregressive_rmse.csv"
REL_L2_CSV = OUTPUT_DIR / "openfwi_autoregressive_rel_l2.csv"
OUTPUT_STEM = OUTPUT_DIR / "openfwi_autoregressive_rmse_rel_l2"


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


def _empty_curves() -> dict[str, dict[str, list[float]]]:
    return {
        case_name: {"times": [], "AFNO": [], "PAFNO": []}
        for case_name in OPENFWI_CASE_SPECS
    }


def load_rmse_curves(path: Path = RMSE_CSV) -> dict[str, dict[str, np.ndarray]]:
    """Load the saved 70x70 OpenFWI physical-space RMSE curves."""
    curves = _empty_curves()
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            case_name = row["case"]
            if row["suite"] != "openfwi" or case_name not in curves:
                continue
            curves[case_name]["times"].append(float(row["time_s"]))
            curves[case_name]["AFNO"].append(float(row["afno_rmse"]))
            curves[case_name]["PAFNO"].append(float(row["pafno_rmse"]))
    return _to_arrays(curves, path)


def load_rel_l2_curves(
    path: Path = REL_L2_CSV,
) -> dict[str, dict[str, np.ndarray]]:
    """Load the saved 70x70 OpenFWI relative-L2 curves."""
    curves = _empty_curves()
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            case_name = row["case"]
            if int(row["resolution"]) != 70 or case_name not in curves:
                continue
            curves[case_name]["times"].append(float(row["time_s"]))
            curves[case_name]["AFNO"].append(float(row["afno_rel_l2"]))
            curves[case_name]["PAFNO"].append(float(row["pafno_rel_l2"]))
    return _to_arrays(curves, path)


def _to_arrays(
    curves: dict[str, dict[str, list[float]]], source: Path
) -> dict[str, dict[str, np.ndarray]]:
    for case_name, panel in curves.items():
        if not panel["times"]:
            raise ValueError(f"No curve found for {case_name} in {source}")
        for key, values in panel.items():
            panel[key] = np.asarray(values, dtype=np.float64)
    return curves


def _set_panel_limits(ax: plt.Axes, panel: dict[str, np.ndarray]) -> None:
    panel_min = min(float(np.min(panel[name])) for name in METHODS)
    panel_max = max(float(np.max(panel[name])) for name in METHODS)
    span = max(panel_max - panel_min, 1.0e-8)
    ax.set_ylim(max(0.0, panel_min - 0.08 * span), panel_max + 0.08 * span)
    ax.set_xlim(float(panel["times"][0]), float(panel["times"][-1]))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))


def plot_openfwi_metrics() -> None:
    metric_rows = (
        ("RMSE", load_rmse_curves()),
        ("Rel L2", load_rel_l2_curves()),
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

    for row, (metric_name, curves) in enumerate(metric_rows):
        for col, (case_name, case_spec) in enumerate(OPENFWI_CASE_SPECS.items()):
            ax = axes[row][col]
            panel = curves[case_name]
            for method in METHODS:
                ax.plot(
                    panel["times"],
                    panel[method],
                    color=COLORS[method],
                    linewidth=2.0,
                    label=DISPLAY_NAMES[method],
                )

            _set_panel_limits(ax, panel)
            ax.set_title(case_spec["title"], pad=6)
            ax.set_xlabel("Time (s)")
            ax.set_ylabel(metric_name)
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

    # Keep the method key at the right edge of each row instead of repeating
    # the same two line labels inside all eight panels.
    _add_method_colorbar(fig, "AFNO", 0.72)
    _add_method_colorbar(fig, "PAFNO", 0.28)

    for extension in ("pdf", "png"):
        output_path = OUTPUT_STEM.with_suffix(f".{extension}")
        fig.savefig(output_path, dpi=1200, bbox_inches="tight")
        print(f"saved: {output_path}")
    plt.close(fig)


if __name__ == "__main__":
    plot_openfwi_metrics()
