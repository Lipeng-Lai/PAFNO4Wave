from __future__ import annotations

import csv
import json
from pathlib import Path
import re

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = Path(__file__).resolve().parent

METHODS = {
    "FNO": {
        "directory": ROOT / "checkpoint/openfwi/FNO",
        "validation_pattern": r"Val Huber\(delta=1\):\s*([0-9.eE+-]+)",
        "color": "#0072B2",
    },
    "AFNO": {
        "directory": ROOT / "checkpoint/openfwi/AFNO",
        "validation_pattern": r"Val P=0 Huber\(delta=1\):\s*([0-9.eE+-]+)",
        "color": "#E69F00",
    },
    "PAFNO": {
        "directory": ROOT / "checkpoint/openfwi/PAFNO",
        "validation_pattern": r"Val P=0 Huber\(delta=1\):\s*([0-9.eE+-]+)",
        "color": "#009E73",
    },
}

EPOCH_PATTERN = re.compile(r"Epoch \[(\d+)/(\d+)\]")
TRAIN_PATTERN = re.compile(r"Train Huber\(delta=1\):\s*([0-9.eE+-]+)")


def _parse_log(path: Path, validation_pattern: str) -> dict[int, tuple[float, float]]:
    validation_regex = re.compile(validation_pattern)
    rows: dict[int, tuple[float, float]] = {}
    text = path.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
    for line in text.splitlines():
        epoch_match = EPOCH_PATTERN.search(line)
        train_match = TRAIN_PATTERN.search(line)
        validation_match = validation_regex.search(line)
        if epoch_match and train_match and validation_match:
            rows[int(epoch_match.group(1))] = (
                float(train_match.group(1)),
                float(validation_match.group(1)),
            )
    return rows


def _merge_logs(
    directory: Path, validation_pattern: str
) -> tuple[list[Path], dict[int, tuple[float, float]]]:
    paths = sorted(directory.glob("*runlog.txt"), key=lambda path: path.stat().st_mtime)
    merged_rows: dict[int, tuple[float, float]] = {}
    used_paths = []
    for path in paths:
        rows = _parse_log(path, validation_pattern)
        if rows:
            merged_rows.update(rows)
            used_paths.append(path)
    if not merged_rows:
        raise FileNotFoundError(f"No parseable training log found in {directory}")
    return used_paths, merged_rows


def main() -> None:
    curves = {}
    for name, spec in METHODS.items():
        log_paths, rows = _merge_logs(spec["directory"], spec["validation_pattern"])
        curves[name] = {"log_paths": log_paths, "rows": rows}
        print(
            f"{name}: logs={[path.name for path in log_paths]}, "
            f"epochs={len(rows)}, last={max(rows)}"
        )

    common_epochs = sorted(set.intersection(*(set(item["rows"]) for item in curves.values())))
    if not common_epochs:
        raise RuntimeError("The selected logs have no common epochs")

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 14,
            "axes.labelweight": "bold",
            "axes.titleweight": "bold",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2), sharex=True)
    for name, spec in METHODS.items():
        rows = curves[name]["rows"]
        epochs = sorted(rows)
        axes[0].plot(
            epochs,
            [rows[epoch][0] for epoch in epochs],
            color=spec["color"],
            linewidth=2.0,
            label=spec.get("display_name", name),
        )
        axes[1].plot(
            epochs,
            [rows[epoch][1] for epoch in epochs],
            color=spec["color"],
            linewidth=2.0,
            label=spec.get("display_name", name),
        )

    for panel, (ax, title) in enumerate(
        zip(axes, ("Training Loss", "Autoregressive Validation Loss"))
    ):
        ax.set_title(title, pad=8)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(r"Smooth $\mathbf{L_1}$ Loss")
        ax.set_yscale("log")
        ax.set_xlim(1, max(max(item["rows"]) for item in curves.values()))
        ax.grid(True, which="major", linestyle="--", alpha=0.30)
        ax.text(
            -0.10,
            1.07,
            f"({chr(ord('a') + panel)})",
            transform=ax.transAxes,
            fontsize=16,
            fontweight="bold",
        )
        ax.legend(frameon=False, ncol=3, loc="upper right")

    fig.tight_layout(w_pad=2.2)
    output_stem = OUTPUT_DIR / "loss_curves"
    fig.savefig(output_stem.with_suffix(".pdf"), dpi=1200, bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".png"), dpi=1200, bbox_inches="tight")
    plt.close(fig)

    csv_path = output_stem.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        header = ["epoch"]
        for name in METHODS:
            header.extend((f"{name.lower()}_train_huber", f"{name.lower()}_val_p0_huber"))
        writer.writerow(header)
        for epoch in common_epochs:
            row = [epoch]
            for name in METHODS:
                row.extend(curves[name]["rows"][epoch])
            writer.writerow(row)

    metrics = {}
    for name, item in curves.items():
        rows = item["rows"]
        last_epoch = max(rows)
        best_epoch = min(rows, key=lambda epoch: rows[epoch][1])
        metrics[name] = {
            "log_paths": [str(path) for path in item["log_paths"]],
            "last_epoch": last_epoch,
            "final_train_huber": rows[last_epoch][0],
            "final_validation_p0_huber": rows[last_epoch][1],
            "best_validation_p0_epoch": best_epoch,
            "best_validation_p0_huber": rows[best_epoch][1],
            "validation_note": (
                "ordinary one-shot validation (P is not applicable)"
                if name == "FNO"
                else "pure autoregressive validation with P=0"
            ),
        }
    metrics_path = OUTPUT_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"saved: {output_stem.with_suffix('.pdf')}")
    print(f"saved: {output_stem.with_suffix('.png')}")
    print(f"saved: {csv_path}")
    print(f"saved: {metrics_path}")


if __name__ == "__main__":
    main()
