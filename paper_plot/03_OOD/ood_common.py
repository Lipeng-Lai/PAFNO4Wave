"""Evaluation helpers for the four migrated out-of-distribution cases."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np


OUTPUT_DIR = Path(__file__).resolve().parent
PAPER_PLOT_DIR = OUTPUT_DIR.parent
ROOT = PAPER_PLOT_DIR.parent
TEST_DIR = ROOT / "dataset/test"
if str(PAPER_PLOT_DIR) not in sys.path:
    sys.path.insert(0, str(PAPER_PLOT_DIR))

from forward_evaluation_common import evaluate_velocity  # noqa: E402


FRAME_INDEX = 25
REFERENCE_SIZE = 70
RESOLUTION_SIZE = 140
CASE_SPECS = {
    "01Marmousi": {
        "velocity_title": "Marmousi Velocity Model",
        "source_70": (25, 2),
        "path_70": TEST_DIR / "Marmousi_vel_70x70.npy",
        "path_140": TEST_DIR / "Marmousi_vel_140x140.npy",
    },
    "02SEGEAGE-Salt": {
        "velocity_title": "SEG/EAGE Salt Velocity Model",
        "source_70": (35, 4),
        "path_70": TEST_DIR / "SEGEAGE_vel_70x70.npy",
        "path_140": TEST_DIR / "SEGEAGE_vel_140x140.npy",
    },
    "04Overthrust": {
        "velocity_title": "Overthrust Velocity Model",
        "source_70": (55, 8),
        "path_70": TEST_DIR / "Overthrust_vel_70x70.npy",
        "path_140": TEST_DIR / "Overthrust_vel_140x140.npy",
    },
    "03Otway": {
        "velocity_title": "Otway Velocity Model",
        "source_70": (55, 8),
        "path_70": TEST_DIR / "Otway_vel_70x70.npy",
        "path_140": TEST_DIR / "Otway_vel_140x140.npy",
    },
}
PAPER_CASE_NAMES = tuple(CASE_SPECS)


def prepare_velocity_datasets() -> None:
    """Validate the prepared velocity arrays shipped with PAFNO4Wave."""
    for spec in CASE_SPECS.values():
        for resolution in (REFERENCE_SIZE, RESOLUTION_SIZE):
            path = spec[f"path_{resolution}"]
            if not path.is_file():
                raise FileNotFoundError(f"Missing migrated velocity model: {path}")
            velocity = np.load(path, mmap_mode="r", allow_pickle=False)
            if velocity.shape != (resolution, resolution):
                raise ValueError(
                    f"Unexpected velocity shape in {path}: {velocity.shape}"
                )
            if not np.isfinite(velocity).all() or np.any(velocity <= 0):
                raise ValueError(f"Velocity must be finite and positive: {path}")


def run_case(case_name: str, *, resolution: int) -> dict:
    if case_name not in CASE_SPECS:
        raise ValueError(f"Unknown out-of-distribution case: {case_name}")
    if resolution not in (REFERENCE_SIZE, RESOLUTION_SIZE):
        raise ValueError(f"Unsupported resolution: {resolution}")
    prepare_velocity_datasets()
    spec = CASE_SPECS[case_name]
    velocity_path = spec[f"path_{resolution}"]
    velocity = np.load(velocity_path, allow_pickle=False).astype(np.float32)
    scale = resolution / REFERENCE_SIZE
    source_x = int(round(spec["source_70"][0] * scale))
    source_z = int(round(spec["source_70"][1] * scale))
    suffix = "" if resolution == REFERENCE_SIZE else "_140x140"
    metrics_name = (
        "metrics.json" if resolution == REFERENCE_SIZE else "resolution_metrics.json"
    )
    return evaluate_velocity(
        velocity=velocity,
        source_x=source_x,
        source_z=source_z,
        grid_spacing_m=700.0 / resolution,
        frame_index=FRAME_INDEX,
        velocity_title=spec["velocity_title"],
        output_stem=OUTPUT_DIR / f"{case_name}{suffix}",
        metrics_path=OUTPUT_DIR / metrics_name,
        metrics_key=case_name,
        spatial_ticks=(0, 20, 40, 60, 80, 100, 120, 140)
        if resolution == RESOLUTION_SIZE
        else (0, 20, 40, 60),
        metadata={
            "data_path": str(velocity_path),
            "source_at_70x70": {
                "x": spec["source_70"][0],
                "z": spec["source_70"][1],
            },
            "resampling": "prepared velocity model bundled with PAFNO4Wave",
        },
    )


def prune_metrics(metrics_path: Path) -> None:
    """Keep only the four cases included in the paper comparison."""
    metrics_path = Path(metrics_path)
    if not metrics_path.exists():
        return
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    filtered = {name: metrics[name] for name in PAPER_CASE_NAMES if name in metrics}
    temporary_path = metrics_path.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(filtered, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary_path.replace(metrics_path)


__all__ = [
    "CASE_SPECS",
    "PAPER_CASE_NAMES",
    "prepare_velocity_datasets",
    "prune_metrics",
    "run_case",
]
