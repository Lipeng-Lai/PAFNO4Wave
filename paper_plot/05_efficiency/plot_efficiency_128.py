"""Plot the 128x128 PAFNO/Deepwave timing table and speedups."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


OUTPUT_DIR = Path(__file__).resolve().parent
METHODS = ("PAFNO", "Deepwave GPU", "Deepwave CPU")
DISPLAY_NAMES = ("PAFNO", "Deepwave GPU", "Deepwave CPU")
COLORS = ("#009E73", "#E69F00", "#737B8C")


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"No benchmark rows found in {path}")
    missing = set(METHODS) - {row["method"] for row in rows}
    if missing:
        raise ValueError(f"Missing methods in {path}: {sorted(missing)}")
    return rows


def aggregate(rows: list[dict[str, str]]) -> dict[str, dict[str, float]]:
    values = {
        method: np.asarray(
            [float(row["latency_ms"]) for row in rows if row["method"] == method],
            dtype=np.float64,
        )
        for method in METHODS
    }
    cpu_mean = float(values["Deepwave CPU"].mean())
    summary = {}
    for method in METHODS:
        samples = values[method]
        mean = float(samples.mean())
        summary[method] = {
            "count": float(samples.size),
            "mean_ms": mean,
            "median_ms": float(np.median(samples)),
            "std_ms": float(samples.std(ddof=1)) if samples.size > 1 else 0.0,
            "min_ms": float(samples.min()),
            "max_ms": float(samples.max()),
            "throughput": 1000.0 / mean,
            "speedup": cpu_mean / mean,
        }
    return summary


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 12,
            "axes.labelweight": "bold",
            "axes.titleweight": "bold",
        }
    )


def plot_results(csv_path: Path, output_dir: Path) -> None:
    rows = load_rows(csv_path)
    summary = aggregate(rows)
    configure_style()
    output_dir.mkdir(parents=True, exist_ok=True)

    table_columns = (
        "Method",
        "Device",
        "Mean (ms)",
        "Median (ms)",
        "Std (ms)",
        "Models/source-batches/s",
        "Speedup vs CPU",
    )
    table_rows = []
    for method, display in zip(METHODS, DISPLAY_NAMES):
        item = summary[method]
        device = "CPU" if method == "Deepwave CPU" else "GPU"
        table_rows.append(
            [
                display,
                device,
                f"{item['mean_ms']:.3f}",
                f"{item['median_ms']:.3f}",
                f"{item['std_ms']:.3f}",
                f"{item['throughput']:.3f}",
                f"{item['speedup']:.3f}×",
            ]
        )

    fig, (table_ax, speed_ax) = plt.subplots(
        1, 2, figsize=(13.5, 5.0), gridspec_kw={"width_ratios": (1.55, 1.0)}
    )
    table_ax.axis("off")
    table_ax.set_title(
        "128×128, 60-frame inference timing\n10 velocity models × 4 simultaneous sources",
        fontsize=15,
        pad=16,
    )
    table = table_ax.table(
        cellText=table_rows,
        colLabels=table_columns,
        cellLoc="center",
        colLoc="center",
        loc="center",
        colWidths=[0.19, 0.11, 0.14, 0.14, 0.12, 0.12, 0.18],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10.5)
    table.scale(1.0, 2.0)
    for column in range(len(table_columns)):
        cell = table[0, column]
        cell.set_facecolor("#333333")
        cell.set_text_props(color="white", weight="bold")
    for row in range(1, len(table_rows) + 1):
        for column in range(len(table_columns)):
            cell = table[row, column]
            cell.set_facecolor("#F2F2F2" if row % 2 else "#FFFFFF")
            cell.set_edgecolor("#B0B0B0")
    table_ax.text(
        0.0,
        0.02,
        "PAFNO: 5 input frames + 55 autoregressive predictions; "
        "Deepwave: dt=0.001 s, saved every 0.012 s.",
        transform=table_ax.transAxes,
        fontsize=9.5,
        va="bottom",
    )

    x = np.arange(len(METHODS))
    speedups = [summary[method]["speedup"] for method in METHODS]
    bars = speed_ax.bar(x, speedups, color=COLORS, edgecolor="black", linewidth=0.8)
    speed_ax.axhline(1.0, color="0.25", linestyle="--", linewidth=1.0)
    speed_ax.set_xticks(x, DISPLAY_NAMES)
    speed_ax.set_ylabel("Speedup relative to Deepwave CPU")
    speed_ax.set_title("Acceleration ratio", fontsize=15, pad=12)
    speed_ax.grid(axis="y", linestyle="--", alpha=0.3)
    speed_ax.set_ylim(0, max(speedups) * 1.25)
    for bar, value in zip(bars, speedups):
        speed_ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.2f}×",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    fig.subplots_adjust(left=0.03, right=0.98, bottom=0.16, top=0.86, wspace=0.18)
    combined = output_dir / "efficiency_128_table_speedup"
    fig.savefig(combined.with_suffix(".pdf"), dpi=1200, bbox_inches="tight")
    fig.savefig(combined.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)

    table_only, table_ax = plt.subplots(figsize=(11.5, 3.6))
    table_ax.axis("off")
    table_ax.table(
        cellText=table_rows,
        colLabels=table_columns,
        cellLoc="center",
        colLoc="center",
        loc="center",
        colWidths=[0.18, 0.10, 0.13, 0.13, 0.11, 0.11, 0.17],
    ).scale(1.0, 2.2)
    table_only.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.10)
    table_only.savefig(
        (output_dir / "efficiency_128_table.pdf"), dpi=1200, bbox_inches="tight"
    )
    table_only.savefig(
        (output_dir / "efficiency_128_table.png"), dpi=600, bbox_inches="tight"
    )
    plt.close(table_only)
    print(f"saved: {combined.with_suffix('.pdf')}")
    print(f"saved: {output_dir / 'efficiency_128_table.pdf'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=OUTPUT_DIR / "efficiency_128_raw.csv")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    plot_results(args.csv, args.output_dir)


if __name__ == "__main__":
    main()
