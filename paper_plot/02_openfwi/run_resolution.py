"""Run the four fixed OpenFWI cases at 140x140 resolution."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np


OUTPUT_DIR = Path(__file__).resolve().parent
PAPER_PLOT_DIR = OUTPUT_DIR.parent
ROOT = PAPER_PLOT_DIR.parent
if str(PAPER_PLOT_DIR) not in sys.path:
    sys.path.insert(0, str(PAPER_PLOT_DIR))

from forward_evaluation_common import evaluate_velocity, resize_velocity


REFERENCE_SIZE = 70
TARGET_SIZE = 140
GRID_SPACING_M = 5.0
FRAME_INDEX = 25
CASE_SPECS = {
    "01CurveVel-A": {
        "data_path": ROOT / "dataset/test/CurveVel-A.npy",
        "sample_index": 493,
        "source": (21, 2),
        "velocity_title": "CurveVel-A Velocity Model",
    },
    "02FlatFault-B": {
        "data_path": ROOT / "dataset/test/FlatFault-B.npy",
        "sample_index": 399,
        "source": (31, 2),
        "velocity_title": "FlatFault-B Velocity Model",
    },
    "03FlatFault-A": {
        "data_path": ROOT / "dataset/test/FlatFault-A.npy",
        "sample_index": 292,
        "source": (41, 2),
        "velocity_title": "FlatFault-A Velocity Model",
    },
    "04CurveVel-B": {
        "data_path": ROOT / "dataset/test/CurveVel-B.npy",
        "sample_index": 486,
        "source": (51, 2),
        "velocity_title": "CurveVel-B Velocity Model",
    },
}


def run_case(case_name: str) -> dict:
    spec = CASE_SPECS[case_name]
    data = np.load(spec["data_path"], mmap_mode="r", allow_pickle=False)
    if data.ndim != 4 or data.shape[1:] != (1, 70, 70):
        raise ValueError(f"Unexpected OpenFWI velocity shape: {data.shape}")
    velocity_70 = np.asarray(
        data[spec["sample_index"], 0].T, dtype=np.float32
    ).copy()
    velocity_140 = resize_velocity(velocity_70, TARGET_SIZE, mode="bilinear")
    source_x, source_z = (
        int(round(coordinate * TARGET_SIZE / REFERENCE_SIZE))
        for coordinate in spec["source"]
    )
    return evaluate_velocity(
        velocity=velocity_140,
        source_x=source_x,
        source_z=source_z,
        grid_spacing_m=GRID_SPACING_M,
        frame_index=FRAME_INDEX,
        velocity_title=spec["velocity_title"],
        output_stem=OUTPUT_DIR / f"{case_name}_140x140",
        metrics_path=OUTPUT_DIR / "resolution_metrics.json",
        metrics_key=case_name,
        metadata={
            "data_path": str(spec["data_path"]),
            "sample_index": spec["sample_index"],
            "resampling": "70x70 to 140x140 bilinear interpolation",
            "source_at_70x70": {
                "x": spec["source"][0],
                "z": spec["source"][1],
            },
        },
    )


def main() -> None:
    for case_name in CASE_SPECS:
        run_case(case_name)


if __name__ == "__main__":
    main()
