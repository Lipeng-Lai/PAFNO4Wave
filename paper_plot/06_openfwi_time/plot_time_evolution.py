"""Plot time-domain wavefield evolution for the selected cases."""

from __future__ import annotations

import gc
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
OPENFWI_PLOT_DIR = ROOT / "paper_plot/02_openfwi"
if str(OPENFWI_PLOT_DIR) not in sys.path:
    sys.path.insert(0, str(OPENFWI_PLOT_DIR))

from generalization_common import (  # noqa: E402
    METHODS,
    _load_case,
    _load_model,
    _simulate_wavefield,
)


OUTPUT_DIR = Path(__file__).resolve().parent
STEPS = (12, 18, 24, 30)
FRAME_INDICES = tuple(step - 1 for step in STEPS)
METHOD_NAMES = ("AFNO", "PAFNO")
WAVEFIELD_AMPLITUDE_LIMIT = 4.0
SPATIAL_TICKS = (0, 20, 40, 60)
CASES = {
    "02FlatFault-B": {
        "data_path": ROOT / "dataset/test/FlatFault-B.npy",
        "sample_index": 399,
        "source_x": 31,
        "source_z": 2,
    },
    "03FlatFault-A": {
        "data_path": ROOT / "dataset/test/FlatFault-A.npy",
        "sample_index": 292,
        "source_x": 41,
        "source_z": 2,
    },
    "01Marmousi": {
        "data_path": ROOT / "dataset/test/Marmousi_vel_70x70.npy",
        "sample_index": 0,
        "source_x": 25,
        "source_z": 2,
    },
}


def load_case(
    case_name: str,
    spec: dict,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Load a case without changing the prepared Marmousi orientation."""
    if case_name == "01Marmousi":
        velocity = np.load(spec["data_path"], allow_pickle=False).astype(
            np.float32,
            copy=False,
        )
        if velocity.shape != (70, 70):
            raise ValueError(f"Unexpected prepared Marmousi shape: {velocity.shape}")
        truth = _simulate_wavefield(
            velocity,
            spec["source_x"],
            spec["source_z"],
            device,
        )
        return velocity, truth

    return _load_case(
        spec["data_path"],
        spec["source_x"],
        spec["source_z"],
        device,
        spec["sample_index"],
        marmousi_crop=spec.get("marmousi_crop"),
        array_crop=spec.get("array_crop"),
    )


@torch.inference_mode()
def predict_rollouts(
    velocity: np.ndarray,
    truth: np.ndarray,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Run the AFNO and PAFNO autoregressive rollouts."""
    with np.load(ROOT / "checkpoint/openfwi/normalization.npz") as stats:
        mean, std = float(stats["w_mean"]), float(stats["w_std"])
    normalized = ((truth - mean) / std).astype(np.float32)
    predictions: dict[str, np.ndarray] = {}

    for name in METHOD_NAMES:
        model, config = _load_model(*METHODS[name], device)
        history_steps = int(config.data.history_steps)
        velocity_input = torch.from_numpy(
            (velocity / float(config.data.velocity_scale)).astype(np.float32)
        ).to(device)[None, ..., None]
        history = torch.from_numpy(
            normalized[:history_steps].transpose(1, 2, 0)
        ).to(device)[None]
        frames = [history]
        for _ in range(history_steps, truth.shape[0]):
            frame = model(torch.cat((velocity_input, history), dim=-1))
            frames.append(frame)
            history = torch.cat((history[..., 1:], frame), dim=-1)
        prediction = torch.cat(frames, dim=-1)[0]
        predictions[name] = (
            prediction.cpu().numpy().transpose(2, 0, 1) * std + mean
        )
        del model, prediction, velocity_input, history, frames
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return predictions


def plot_time_domain(
    case_name: str,
    velocity: np.ndarray,
    truth: np.ndarray,
    predictions: dict[str, np.ndarray],
) -> tuple[Path, Path]:
    """Write the AFNO/PAFNO wavefield and residual comparison."""
    nx, nz = velocity.shape
    extent = (0, nx, nz, 0)
    fig = plt.figure(figsize=(12.2, 5.0))
    outer = fig.add_gridspec(
        1,
        2,
        width_ratios=(1, 1),
        wspace=0.19,
        left=0.06,
        right=0.97,
        bottom=0.16,
        top=0.90,
    )
    groups = (
        ("AFNO", "Ground Truth - AFNO"),
        ("PAFNO", "Ground Truth - PAFNO"),
    )
    for group_index, (method_name, residual_name) in enumerate(groups):
        inner = outer[0, group_index].subgridspec(
            3,
            5,
            width_ratios=(1, 1, 1, 1, 0.065),
            wspace=0.08,
            hspace=0.20,
        )
        axes = [
            [fig.add_subplot(inner[row, col]) for col in range(4)]
            for row in range(3)
        ]
        colorbar_axis = fig.add_subplot(inner[:, 4])
        row_names = ("Ground Truth", method_name, residual_name)
        row_fields = (
            [truth[index] for index in FRAME_INDICES],
            [predictions[method_name][index] for index in FRAME_INDICES],
            [
                truth[index] - predictions[method_name][index]
                for index in FRAME_INDICES
            ],
        )
        last_image = None
        for row, (row_name, row_data) in enumerate(zip(row_names, row_fields)):
            for column, field in enumerate(row_data):
                last_image = axes[row][column].imshow(
                    field.T,
                    cmap="seismic",
                    vmin=-WAVEFIELD_AMPLITUDE_LIMIT,
                    vmax=WAVEFIELD_AMPLITUDE_LIMIT,
                    extent=extent,
                    interpolation="bilinear",
                )
                axes[row][column].set_title(
                    row_name,
                    pad=3,
                    fontsize=7.2 if row == 2 else 8.5,
                )
                axes[row][column].set_xlim(0, nx)
                axes[row][column].set_ylim(nz, 0)
                axes[row][column].set_xticks(SPATIAL_TICKS)
                axes[row][column].set_yticks(SPATIAL_TICKS)
                axes[row][column].tick_params(
                    direction="out",
                    length=3,
                    width=0.8,
                    labelbottom=(row == 2),
                    labelleft=(column == 0),
                )
                for spine in axes[row][column].spines.values():
                    spine.set_linewidth(0.8)
        colorbar = fig.colorbar(
            last_image,
            cax=colorbar_axis,
            ticks=(-WAVEFIELD_AMPLITUDE_LIMIT, 0, WAVEFIELD_AMPLITUDE_LIMIT),
        )
        colorbar.ax.tick_params(length=2.5, width=0.7, labelsize=8)
        colorbar.set_label("Amplitude", fontsize=8.5)

    fig.text(0.285, 0.025, "(a)", ha="center", va="bottom", fontsize=15)
    fig.text(0.715, 0.025, "(b)", ha="center", va="bottom", fontsize=15)
    output_stem = OUTPUT_DIR / f"{case_name}_time"
    fig.savefig(output_stem.with_suffix(".pdf"), dpi=1200, bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".png"), dpi=1200, bbox_inches="tight")
    plt.close(fig)
    return output_stem.with_suffix(".pdf"), output_stem.with_suffix(".png")


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 9,
            "axes.titleweight": "normal",
        }
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for case_name, spec in CASES.items():
        print(f"loading {case_name}; device={device}")
        velocity, truth = load_case(case_name, spec, device)
        predictions = predict_rollouts(velocity, truth, device)
        for path in plot_time_domain(case_name, velocity, truth, predictions):
            print(f"saved: {path}")
        del velocity, truth, predictions
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
