"""Create a 2x2 efficiency comparison across four resolutions."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator, NullFormatter


OUTPUT_DIR = Path(__file__).resolve().parent
METHODS = ("FNO", "PAFNO", "Deepwave GPU", "Deepwave CPU")
DISPLAY_NAMES = ("FNO", "PAFNO", "Deepwave\nGPU", "Deepwave\nCPU")
COLORS = ("#0072B2", "#009E73", "#E69F00", "#737B8C")
RESOLUTIONS = (100, 200, 300, 400)
PANEL_LABELS = {100: "a", 200: "b", 300: "c", 400: "d"}


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"No benchmark rows found in {path}")
    missing = set(METHODS) - {row["method"] for row in rows}
    if missing:
        raise ValueError(f"Missing methods in {path}: {sorted(missing)}")
    return rows


def per_case_speedups(
    rows: list[dict[str, str]], method: str
) -> np.ndarray:
    cases = sorted({row["case"] for row in rows})
    speedups = []
    for case in cases:
        baseline = np.median(
            [
                float(row["latency_ms"])
                for row in rows
                if row["case"] == case and row["method"] == "Deepwave CPU"
            ]
        )
        latency = np.median(
            [
                float(row["latency_ms"])
                for row in rows
                if row["case"] == case and row["method"] == method
            ]
        )
        speedups.append(baseline / latency)
    return np.asarray(speedups, dtype=np.float64)


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 13,
            "axes.labelweight": "bold",
            "axes.titleweight": "bold",
        }
    )


def draw_resolution(
    rows: list[dict[str, str]],
    resolution: int,
    ax: plt.Axes,
) -> None:
    selected = [row for row in rows if int(row["resolution"]) == resolution]
    if not selected:
        raise ValueError(f"No {resolution}x{resolution} rows found")

    x = np.arange(len(METHODS))
    values = [per_case_speedups(selected, method) for method in METHODS]
    medians = np.asarray([np.median(item) for item in values])
    q25 = np.asarray([np.percentile(item, 25) for item in values])
    q75 = np.asarray([np.percentile(item, 75) for item in values])
    errors = np.vstack((medians - q25, q75 - medians))

    ax.bar(
        x,
        medians,
        color=COLORS,
        edgecolor="black",
        linewidth=0.8,
        yerr=errors,
        capsize=4,
        error_kw={"linewidth": 1.1},
        zorder=3,
    )
    ax.axhline(1.0, color="0.25", linestyle="--", linewidth=1.0, zorder=2)
    ax.set_yscale("log")
    ax.set_ylim(top=np.max(q75) * 2.5)
    ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=10))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel("Speedup relative to Deepwave CPU", fontsize=13)
    ax.set_title(
        f"Speedup (Resolution:{resolution} $\\times$ {resolution})",
        pad=9,
        fontsize=15,
    )
    ax.set_xticks(x, DISPLAY_NAMES)
    ax.grid(axis="y", which="major", linestyle="--", alpha=0.30, zorder=0)
    ax.tick_params(direction="out", length=4, width=0.8, labelsize=12)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)

    for index, value in enumerate(medians):
        ax.text(
            index,
            q75[index] * 1.10,
            f"{value:.1f}x",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
            color="black",
        )

    ax.text(
        -0.10,
        1.04,
        f"({PANEL_LABELS[resolution]})",
        transform=ax.transAxes,
        fontsize=14,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def plot_results(csv_path: Path, output_dir: Path) -> None:
    rows = load_rows(csv_path)
    available = sorted({int(row["resolution"]) for row in rows})
    unsupported = set(available) - set(RESOLUTIONS)
    if unsupported:
        raise ValueError(f"Unsupported resolutions in CSV: {sorted(unsupported)}")
    configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.2))
    for ax, resolution in zip(axes.flat, RESOLUTIONS):
        if resolution in available:
            draw_resolution(rows, resolution, ax)
        else:
            ax.set_visible(False)

    fig.subplots_adjust(
        left=0.09,
        right=0.99,
        bottom=0.10,
        top=0.94,
        hspace=0.34,
        wspace=0.24,
    )
    output_stem = output_dir / "efficiency_comparison"
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_stem.with_suffix(".pdf"), dpi=1200, bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {output_stem.with_suffix('.pdf')}")
    print(f"saved: {output_stem.with_suffix('.png')}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        type=Path,
        default=OUTPUT_DIR / "efficiency_raw.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
    )
    args = parser.parse_args()
    plot_results(args.csv, args.output_dir)


if __name__ == "__main__":
    main()
