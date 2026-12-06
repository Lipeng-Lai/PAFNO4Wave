from __future__ import annotations

import gc
import json
from pathlib import Path
import sys

import deepwave
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.get_config import get_config
from models import build_model


METHODS = {
    "FNO": ("configs/openfwi/FNO.yaml", "checkpoint/openfwi/FNO/model_best.pth"),
    "AFNO": (
        "configs/openfwi/AFNO.yaml",
        "checkpoint/openfwi/AFNO/model_best.pth",
    ),
    "PAFNO": (
        "configs/openfwi/PAFNO.yaml",
        "checkpoint/openfwi/PAFNO/model_best.pth",
    ),
}
DISPLAY_NAMES = {"FNO": "FNO", "AFNO": "AFNO", "PAFNO": "PAFNO"}

DT = 0.001
NT = 500
SAVE_EVERY = 10
FREQUENCY = 20.0
RICKER_PEAK_TIME = 0.04
PML_WIDTH = 20
ACCURACY = 4
REFERENCE_GRID_SPACING = 10.0
PML_PHYSICAL_WIDTH = PML_WIDTH * REFERENCE_GRID_SPACING
SOURCE_MARKER_SIZE = 13
WAVEFIELD_AMPLITUDE_LIMIT = 4.0
SPATIAL_TICKS = (0, 20, 40, 60)


def _load_model(config_path: str, checkpoint_path: str, device: torch.device):
    config = get_config(ROOT / config_path)
    model = build_model(config).to(device)
    state = torch.load(ROOT / checkpoint_path, map_location=device, weights_only=False)
    state.pop("_metadata", None)
    if any(key.startswith("module.") for key in state):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state)
    return model.eval(), config


@torch.inference_mode()
def _predict(
    velocity: np.ndarray,
    wavefield: np.ndarray,
    source_x: int,
    source_z: int,
    device: torch.device,
) -> dict[str, np.ndarray]:
    with np.load(ROOT / "checkpoint/openfwi/normalization.npz") as stats:
        mean, std = float(stats["w_mean"]), float(stats["w_std"])
    normalized = ((wavefield - mean) / std).astype(np.float32)
    predictions = {}

    for name, (config_path, checkpoint_path) in METHODS.items():
        model, config = _load_model(config_path, checkpoint_path, device)
        velocity_input = torch.from_numpy(
            (velocity / float(config.data.velocity_scale)).astype(np.float32)
        ).to(device)[None, ..., None]

        if name == "FNO":
            source = torch.zeros_like(velocity_input)
            source[0, source_x, source_z, 0] = 1.0
            prediction = model(torch.cat((velocity_input, source), dim=-1))[0]
        else:
            history_steps = int(config.data.history_steps)
            history = torch.from_numpy(normalized[:history_steps].transpose(1, 2, 0)).to(
                device
            )[None]
            frames = [history]
            for _ in range(history_steps, wavefield.shape[0]):
                frame = model(torch.cat((velocity_input, history), dim=-1))
                frames.append(frame)
                history = torch.cat((history[..., 1:], frame), dim=-1)
            prediction = torch.cat(frames, dim=-1)[0]

        predictions[name] = prediction.cpu().numpy().transpose(2, 0, 1) * std + mean
        del model, prediction, velocity_input
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return predictions


def _simulate_wavefield(
    velocity: np.ndarray,
    source_x: int,
    source_z: int,
    device: torch.device,
    frame_count: int = 50,
    grid_spacing: float = 10.0,
    source_amplitude_scale: float | None = None,
) -> np.ndarray:
    nt = frame_count * SAVE_EVERY
    pml_width = max(1, int(round(PML_PHYSICAL_WIDTH / grid_spacing)))
    source_scale = (
        (REFERENCE_GRID_SPACING / grid_spacing) ** 2
        if source_amplitude_scale is None
        else float(source_amplitude_scale)
    )
    source_amplitudes = (
        source_scale
        * deepwave.wavelets.ricker(FREQUENCY, nt, DT, RICKER_PEAK_TIME)
    ).reshape(1, 1, nt).to(device)
    source_locations = torch.tensor(
        [[[source_z, source_x]]], dtype=torch.long, device=device
    )
    snapshots = []

    def capture(state) -> None:
        if state.step > 0:
            snapshots.append(state.get_wavefield("wavefield_0").detach().cpu().clone())

    velocity_tensor = torch.from_numpy(velocity.T.copy()).to(device)
    with torch.inference_mode():
        result = deepwave.scalar(
            velocity_tensor,
            grid_spacing,
            DT,
            source_amplitudes=source_amplitudes,
            source_locations=source_locations,
            accuracy=ACCURACY,
            pml_width=pml_width,
            pml_freq=FREQUENCY,
            forward_callback=capture,
            callback_frequency=SAVE_EVERY,
            storage_mode="none",
        )
    snapshots.append(
        result[0][
            :, pml_width:-pml_width, pml_width:-pml_width
        ].detach().cpu()
    )
    wavefield = torch.stack(snapshots).permute(1, 3, 2, 0).numpy()[0]
    expected_shape = (*velocity.shape, frame_count)
    if wavefield.shape != expected_shape:
        raise RuntimeError(f"Unexpected Deepwave result: {wavefield.shape}")
    del result, snapshots, velocity_tensor, source_amplitudes, source_locations
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return wavefield.transpose(2, 0, 1).astype(np.float32)


def _load_case(
    data_path: Path,
    source_x: int,
    source_z: int,
    device: torch.device,
    sample_index: int,
    marmousi_crop: tuple[int, int] | None,
    array_crop: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if data_path.is_dir():
        velocity = np.load(data_path / "vel.npy", allow_pickle=False).astype(np.float32)
        wavefield = np.load(
            data_path / f"shot_x{source_x}.npy", allow_pickle=False
        ).astype(np.float32)
        return velocity, wavefield

    if data_path.suffix == ".npy":
        data = np.load(data_path, mmap_mode="r", allow_pickle=False)
        if data.ndim == 4 and data.shape[1:] == (1, 70, 70):
            velocity = np.asarray(data[sample_index, 0].T, dtype=np.float32).copy()
        elif data.ndim == 2 and array_crop is not None:
            x0, z0 = array_crop
            velocity = np.asarray(
                data[z0 : z0 + 70, x0 : x0 + 70].T, dtype=np.float32
            ).copy()
            if velocity.shape != (70, 70):
                raise ValueError(
                    f"Array crop {(x0, z0)} from {data.shape} produced {velocity.shape}"
                )
        else:
            raise ValueError(f"Unexpected test velocity shape: {data.shape}")
    elif data_path.suffix == ".dat" and marmousi_crop is not None:
        raw = np.fromfile(data_path, dtype=np.float32)
        if raw.size != 767 * 270:
            raise ValueError(f"Unexpected Marmousi size: {raw.size}")
        x0, z0 = marmousi_crop
        # The binary file is laid out as (x, z).  Transpose the full model to
        # the conventional image layout (z, x), directly crop 70 x 70, then
        # return (x, z), which is the internal convention used by this script.
        full_velocity_zx = raw.reshape(767, 270).T
        crop_zx = full_velocity_zx[
            z0 : z0 + 70, x0 : x0 + 70
        ]
        if crop_zx.shape != (70, 70):
            raise ValueError(
                f"Marmousi crop {(x0, z0)} produced shape {crop_zx.shape}"
            )
        velocity = crop_zx.T.copy()
    else:
        raise ValueError(f"Unsupported data source: {data_path}")

    return velocity, _simulate_wavefield(velocity, source_x, source_z, device)


def _plot(
    velocity: np.ndarray,
    truth: np.ndarray,
    predictions: dict[str, np.ndarray],
    source_x: int,
    source_z: int,
    frame_index: int,
    velocity_title: str,
    output_stem: Path,
    spatial_ticks: tuple[int, ...] = SPATIAL_TICKS,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 9,
            "axes.titleweight": "bold",
        }
    )
    nx, nz = velocity.shape
    extent = (0, nx, nz, 0)
    ground_truth = truth[frame_index]
    amplitude_limit = WAVEFIELD_AMPLITUDE_LIMIT

    fig = plt.figure(figsize=(12.2, 6.1))
    grid = fig.add_gridspec(
        2,
        5,
        width_ratios=(1, 1, 1, 1, 0.045),
        wspace=0.22,
        hspace=0.30,
        left=0.045,
        right=0.965,
        bottom=0.08,
        top=0.94,
    )
    axes = [[fig.add_subplot(grid[row, col]) for col in range(4)] for row in range(2)]
    wave_cax, velocity_cax = fig.add_subplot(grid[0, 4]), fig.add_subplot(grid[1, 4])

    names = ("FNO", "AFNO", "PAFNO")
    top_fields = [predictions[name][frame_index] for name in names] + [ground_truth]
    top_titles = tuple(DISPLAY_NAMES[name] for name in names) + ("Ground Truth",)
    bottom_fields = [ground_truth - predictions[name][frame_index] for name in names]
    bottom_titles = (
        "Ground Truth - FNO",
        "Ground Truth - AFNO",
        "Ground Truth - PAFNO",
    )

    for col, (field, title) in enumerate(zip(top_fields, top_titles)):
        image = axes[0][col].imshow(
            field.T,
            cmap="seismic",
            vmin=-amplitude_limit,
            vmax=amplitude_limit,
            extent=extent,
            interpolation="bilinear",
        )
        axes[0][col].set_title(title, pad=6)

    for col, (field, title) in enumerate(zip(bottom_fields, bottom_titles)):
        axes[1][col].imshow(
            field.T,
            cmap="seismic",
            vmin=-amplitude_limit,
            vmax=amplitude_limit,
            extent=extent,
            interpolation="bilinear",
        )
        axes[1][col].set_title(title, pad=6)

    velocity_image = axes[1][3].imshow(
        (velocity / 1000.0).T,
        cmap="jet",
        vmin=1.0,
        vmax=5.0,
        extent=extent,
        interpolation="nearest",
    )
    axes[1][3].plot(
        source_x,
        source_z,
        marker="*",
        markersize=SOURCE_MARKER_SIZE,
        markerfacecolor="red",
        markeredgecolor="white",
        markeredgewidth=0.8,
    )
    axes[1][3].set_title(velocity_title, pad=6)

    for panel, ax in enumerate(sum(axes, [])):
        ax.text(
            -0.12,
            1.04,
            f"({chr(ord('a') + panel)})",
            transform=ax.transAxes,
            fontsize=11,
            fontweight="bold",
        )
        ax.set_xlim(0, nx)
        ax.set_ylim(nz, 0)
        ax.set_xticks(spatial_ticks)
        ax.set_yticks(spatial_ticks)
        ax.tick_params(direction="out", length=3, width=0.8)
        for spine in ax.spines.values():
            spine.set_linewidth(0.8)

    wave_colorbar = fig.colorbar(
        image,
        cax=wave_cax,
        ticks=(-WAVEFIELD_AMPLITUDE_LIMIT, 0, WAVEFIELD_AMPLITUDE_LIMIT),
    )
    wave_colorbar.set_label("Amplitude", fontsize=11, fontweight="bold")
    velocity_colorbar = fig.colorbar(velocity_image, cax=velocity_cax)
    velocity_colorbar.set_label("Velocity (km/s)", fontsize=11, fontweight="bold")

    # GridSpec applies the same horizontal spacing to every column, which
    # leaves an unnecessarily large gap before the colorbars.  Reposition the
    # two colorbar axes directly beside the fourth-column panels while keeping
    # the four data-panel axes unchanged.
    colorbar_gap = 0.006
    colorbar_width = 0.012
    for colorbar_axis, adjacent_axis in (
        (wave_cax, axes[0][3]),
        (velocity_cax, axes[1][3]),
    ):
        adjacent_position = adjacent_axis.get_position()
        colorbar_axis.set_position(
            (
                adjacent_position.x1 + colorbar_gap,
                adjacent_position.y0,
                colorbar_width,
                adjacent_position.height,
            )
        )

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_stem.with_suffix(".pdf"), dpi=1200, bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".png"), dpi=1200, bbox_inches="tight")
    plt.close(fig)


def resize_velocity(
    velocity: np.ndarray,
    target_size: int,
    mode: str = "bilinear",
) -> np.ndarray:
    """Resize an ``(x, z)`` velocity model while preserving its value range."""
    velocity_tensor = torch.from_numpy(
        np.asarray(velocity, dtype=np.float32)
    )[None, None]
    interpolation_options = {}
    if mode in {"linear", "bilinear", "bicubic", "trilinear"}:
        interpolation_options["align_corners"] = False
    resized = F.interpolate(
        velocity_tensor,
        size=(target_size, target_size),
        mode=mode,
        **interpolation_options,
    )
    return resized[0, 0].numpy()


def evaluate_velocity(
    *,
    velocity: np.ndarray,
    source_x: int,
    source_z: int,
    grid_spacing_m: float,
    frame_index: int,
    velocity_title: str,
    output_stem: Path,
    metrics_path: Path,
    metrics_key: str,
    metadata: dict | None = None,
    spatial_ticks: tuple[int, ...] = SPATIAL_TICKS,
) -> dict:
    """Simulate, evaluate, plot, and record one prepared velocity model."""
    velocity = np.asarray(velocity, dtype=np.float32)
    if velocity.ndim != 2:
        raise ValueError(f"Expected a 2-D velocity model, got {velocity.shape}")
    nx, nz = velocity.shape
    if not (0 <= source_x < nx and 0 <= source_z < nz):
        raise ValueError(f"Invalid source: ({source_x}, {source_z}) for {velocity.shape}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wavefield = _simulate_wavefield(
        velocity,
        source_x,
        source_z,
        device,
        grid_spacing=grid_spacing_m,
    )
    if not 0 <= frame_index < wavefield.shape[0]:
        raise ValueError(f"frame_index must be in [0, {wavefield.shape[0] - 1}]")

    print(
        f"device={device}; model={metrics_key}; source=({source_x},{source_z}); "
        f"frame={frame_index}"
    )
    predictions = _predict(velocity, wavefield, source_x, source_z, device)
    output_stem = Path(output_stem)
    _plot(
        velocity,
        wavefield,
        predictions,
        source_x,
        source_z,
        frame_index,
        velocity_title,
        output_stem,
        spatial_ticks=spatial_ticks,
    )

    method_metrics = {}
    for name, prediction in predictions.items():
        residual = wavefield[frame_index] - prediction[frame_index]
        rmse = float(np.sqrt(np.mean(residual**2)))
        relative_l2 = float(
            np.linalg.norm(residual)
            / max(np.linalg.norm(wavefield[frame_index]), 1e-12)
        )
        method_metrics[name] = {"rmse": rmse, "rel_l2": relative_l2}
        print(
            f"{name} vs Ground Truth (frame {frame_index}): "
            f"RMSE={rmse:.6e}, RelL2={relative_l2:.6f}"
        )

    source_amplitude_scale = (REFERENCE_GRID_SPACING / grid_spacing_m) ** 2
    result = dict(metadata or {})
    result.update(
        {
            "source": {"x": source_x, "z": source_z},
            "grid_shape": [nx, nz],
            "grid_spacing_m": float(grid_spacing_m),
            "physical_extent_m": [nx * grid_spacing_m, nz * grid_spacing_m],
            "pml_physical_width_m": PML_PHYSICAL_WIDTH,
            "source_amplitude_scale": source_amplitude_scale,
            "frame_index": frame_index,
            "time_s": (frame_index + 1) * DT * SAVE_EVERY,
            "methods": method_metrics,
            "outputs": {
                "pdf": str(output_stem.with_suffix(".pdf")),
                "png": str(output_stem.with_suffix(".png")),
            },
        }
    )

    metrics_path = Path(metrics_path)
    metrics = (
        json.loads(metrics_path.read_text(encoding="utf-8"))
        if metrics_path.exists()
        else {}
    )
    metrics[metrics_key] = result
    temporary_metrics = metrics_path.with_suffix(".tmp")
    temporary_metrics.write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary_metrics.replace(metrics_path)
    print(f"saved: {output_stem.with_suffix('.pdf')}")
    print(f"saved: {output_stem.with_suffix('.png')}")
    print(f"updated: {metrics_path}")
    return result


def generate(
    data_path: Path,
    source_x: int,
    source_z: int,
    frame_index: int,
    velocity_title: str,
    output_name: str,
    sample_index: int = 0,
    marmousi_crop: tuple[int, int] | None = None,
    array_crop: tuple[int, int] | None = None,
) -> None:
    if not data_path.exists():
        raise FileNotFoundError(data_path)
    if not (0 <= source_x < 70 and 0 <= source_z < 70):
        raise ValueError(f"Invalid source: ({source_x}, {source_z})")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    velocity, wavefield = _load_case(
        data_path,
        source_x,
        source_z,
        device,
        sample_index,
        marmousi_crop,
        array_crop,
    )
    if not 0 <= frame_index < wavefield.shape[0]:
        raise ValueError(f"frame_index must be in [0, {wavefield.shape[0] - 1}]")

    print(
        f"device={device}; model={output_name}; source=({source_x},{source_z}); "
        f"frame={frame_index}"
    )
    predictions = _predict(velocity, wavefield, source_x, source_z, device)
    output_stem = Path(__file__).resolve().parent / output_name
    _plot(
        velocity,
        wavefield,
        predictions,
        source_x,
        source_z,
        frame_index,
        velocity_title,
        output_stem,
    )
    case_metrics = {}
    for name, prediction in predictions.items():
        residual = wavefield[frame_index] - prediction[frame_index]
        rmse = float(np.sqrt(np.mean(residual**2)))
        relative_l2 = np.linalg.norm(residual) / max(
            np.linalg.norm(wavefield[frame_index]), 1e-12
        )
        print(
            f"{name} vs Ground Truth (frame {frame_index}): "
            f"RMSE={rmse:.6e}, RelL2={relative_l2:.6f}"
        )
        case_metrics[name] = {"rmse": rmse, "rel_l2": float(relative_l2)}

    metrics_path = output_stem.parent / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    metrics[output_name] = {
        "data_path": str(data_path),
        "sample_index": (
            sample_index
            if data_path.suffix == ".npy" and array_crop is None
            else None
        ),
        "marmousi_crop_xz": list(marmousi_crop) if marmousi_crop else None,
        "array_crop_xz": list(array_crop) if array_crop else None,
        "source": {"x": source_x, "z": source_z},
        "frame_index": frame_index,
        "time_s": (frame_index + 1) * DT * SAVE_EVERY,
        "methods": case_metrics,
    }
    temporary_metrics = metrics_path.with_suffix(".tmp")
    temporary_metrics.write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary_metrics.replace(metrics_path)
    print(f"saved: {output_stem.with_suffix('.pdf')}")
    print(f"saved: {output_stem.with_suffix('.png')}")
    print(f"updated: {metrics_path}")
