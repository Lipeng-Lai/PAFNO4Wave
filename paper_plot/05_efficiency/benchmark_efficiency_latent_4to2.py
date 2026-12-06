"""Benchmark four-frame input and two-frame autoregressive prediction."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import random
import statistics
import sys
from time import perf_counter
from types import SimpleNamespace

import deepwave
import numpy as np
import torch


OUTPUT_DIR = Path(__file__).resolve().parent
ROOT = OUTPUT_DIR.parents[1]
LATENT_ROOT = Path("/home/llp/data/forward/LatentSpaceWave")
DATA_ROOT = ROOT / "dataset/openfwi_dataset/openfwi_dataset_128"
NORMALIZATION = ROOT / "checkpoint/openfwi/normalization.npz"

if str(LATENT_ROOT) not in sys.path:
    sys.path.insert(0, str(LATENT_ROOT))
if str(ROOT) not in sys.path:
    sys.path.insert(1, str(ROOT))

from models.lola import (
    LOLAAutoencoder,
    LOLADenoiser,
    LOLAVelocityEncoder,
    rms_norm,
)

import importlib.util


_FNO_SPEC = importlib.util.spec_from_file_location(
    "pafno_fno2d", ROOT / "models/fno2d.py"
)
if _FNO_SPEC is None or _FNO_SPEC.loader is None:
    raise ImportError("Could not load the current PAFNO FNO2d implementation")
_FNO_MODULE = importlib.util.module_from_spec(_FNO_SPEC)
_FNO_SPEC.loader.exec_module(_FNO_MODULE)
FNO2d = _FNO_MODULE.FNO2d


NX = NZ = 128
TOTAL_FRAMES = 60
HISTORY_STEPS = 4
PREDICTION_STEPS = 2
ROLLOUT_STEPS = TOTAL_FRAMES - HISTORY_STEPS
SHOT_X = (21, 31, 41, 51)
SOURCE_Z = 2
VELOCITY_SCALE = 10000.0
GRID_SPACING = 10.0
INTERNAL_DT = 0.001
DT_SAVE = 0.012
FRAME_INTERVAL_STEPS = round(DT_SAVE / INTERNAL_DT)
INTERNAL_STEPS = TOTAL_FRAMES * FRAME_INTERVAL_STEPS
SOURCE_FREQUENCY = 15.0
SOURCE_PEAK_TIME = 0.04
PML_WIDTH = 20
ACCURACY = 4
LATENT_CHANNELS = 8
LATENT_SIZE = 8
LATENT_ENCODER_CHANNELS = (32, 64, 128, 256, 256)
METHODS = ("LOLA latent", "PAFNO", "Deepwave GPU", "Deepwave CPU")


@dataclass(frozen=True)
class Case:
    family: str
    model_name: str
    model_dir: Path
    source_xs: tuple[int, ...] = SHOT_X
    source_z: int = SOURCE_Z


@dataclass
class PreparedCase:
    case: Case
    wave: torch.Tensor
    velocity_latent_input: torch.Tensor
    pafno_velocity: torch.Tensor
    deepwave_velocity_cpu: torch.Tensor
    deepwave_velocity_gpu: torch.Tensor
    source_amplitudes_cpu: torch.Tensor
    source_amplitudes_gpu: torch.Tensor
    source_locations_cpu: torch.Tensor
    source_locations_gpu: torch.Tensor


class PAFNOConfig:
    modes = (16, 16)
    width = 128
    depth = 4
    activation = "silu"

    def __init__(self, in_channels: int, out_channels: int):
        self.in_channels = in_channels
        self.out_channels = out_channels

    def get(self, name: str, default=None):
        return getattr(self, name, default)


class MultiStepLOLADenoiser(LOLADenoiser):
    """LOLA denoiser head that predicts two latent frames per call."""

    def __init__(self, *args, prediction_steps=PREDICTION_STEPS, **kwargs):
        super().__init__(*args, **kwargs)
        self.prediction_steps = prediction_steps
        self.output = torch.nn.Linear(
            self.output.in_features,
            self.latent_channels * prediction_steps,
        )
        cos, sin = self._rope(
            self.history + prediction_steps,
            self.latent_size,
            self.output.in_features // self.blocks[0].attn.heads,
        )
        self.rope_cos = cos
        self.rope_sin = sin

    def forward(self, history, z_noisy, velocity_latent, diffusion_time, physical_time=None):
        if z_noisy.ndim == 4:
            z_noisy = z_noisy[:, None]
        states = torch.cat((history, z_noisy), dim=1)
        b, t, c, h, w = states.shape
        velocity = velocity_latent[:, None].expand(-1, t, -1, -1, -1)
        clean_mask = torch.ones((b, t, 1, h, w), device=states.device, dtype=states.dtype)
        clean_mask[:, -self.prediction_steps:] = 0
        tokens = torch.cat((states, velocity, clean_mask), dim=2).permute(
            0, 1, 3, 4, 2
        ).reshape(b, t * h * w, -1)
        x = self.input(tokens)
        condition = self.time_embedding(diffusion_time)
        if physical_time is not None:
            condition = condition + self.physical_time_embedding(physical_time, scale=1.0)
        cos = self.rope_cos.to(dtype=x.dtype)
        sin = self.rope_sin.to(dtype=x.dtype)
        for block in self.blocks:
            x = block(x, condition, cos, sin)
        target = self.output(self.norm(x[:, -h * w:]))
        return target.reshape(b, h * w, self.prediction_steps, c).permute(
            0, 2, 3, 1
        ).reshape(b, self.prediction_steps, c, h, w)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-count", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--latent-root", type=Path, default=LATENT_ROOT)
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable bfloat16 autocast for the latent-space network.",
    )
    args = parser.parse_args()
    if args.model_count < 1 or args.repeats < 1 or args.warmup < 0:
        parser.error("model-count and repeats must be positive; warmup cannot be negative")
    return args


def select_cases(model_count: int) -> list[Case]:
    models: list[tuple[str, Path]] = []
    for family in ("CurveVel_A", "FlatFault_B", "Style_A"):
        family_dir = DATA_ROOT / family
        models.extend(
            (family, path)
            for path in sorted(family_dir.glob(f"{family}_*"))
            if path.is_dir()
        )
    models.sort(key=lambda item: (item[0], item[1].name))
    if len(models) < model_count:
        raise ValueError(f"Requested {model_count} models, found {len(models)}")
    cases = []
    for family, model_dir in models[:model_count]:
        velocity = np.load(model_dir / "vel.npy", mmap_mode="r", allow_pickle=False)
        if velocity.shape != (NX, NZ) or velocity.dtype != np.float32:
            raise ValueError(f"Invalid velocity file: {model_dir / 'vel.npy'}")
        for source_x in SHOT_X:
            if not (model_dir / f"shot_x{source_x}.npy").is_file():
                raise FileNotFoundError(model_dir / f"shot_x{source_x}.npy")
        cases.append(Case(family, model_dir.name, model_dir))
    return cases


def load_normalization() -> tuple[float, float]:
    stats = np.load(NORMALIZATION, allow_pickle=False)
    return float(stats["w_mean"]), float(stats["w_std"])


def prepare_case(case: Case, device: torch.device) -> PreparedCase:
    velocity = np.asarray(
        np.load(case.model_dir / "vel.npy", allow_pickle=False), dtype=np.float32
    )
    waves = np.stack(
        [
            np.asarray(
                np.load(case.model_dir / f"shot_x{source_x}.npy", allow_pickle=False),
                dtype=np.float32,
            )
            for source_x in case.source_xs
        ],
        axis=1,
    )
    wave_mean, wave_std = load_normalization()
    wave = torch.from_numpy(((waves - wave_mean) / wave_std).copy())[None].to(device)
    velocity_xz = torch.from_numpy(velocity / VELOCITY_SCALE)
    velocity_latent_input = velocity_xz[None, None].to(device)
    pafno_velocity = velocity_xz[None, ..., None, None].expand(
        1, NX, NZ, len(case.source_xs), 1
    ).contiguous().to(device)

    velocity_zx = torch.from_numpy(velocity.T.copy()).expand(
        len(case.source_xs), -1, -1
    ).contiguous()
    source = deepwave.wavelets.ricker(
        SOURCE_FREQUENCY, INTERNAL_STEPS, INTERNAL_DT, SOURCE_PEAK_TIME
    ).reshape(1, 1, INTERNAL_STEPS).expand(
        len(case.source_xs), 1, INTERNAL_STEPS
    ).contiguous()
    locations = torch.tensor(
        [[[case.source_z, source_x]] for source_x in case.source_xs],
        dtype=torch.long,
    )
    return PreparedCase(
        case=case,
        wave=wave,
        velocity_latent_input=velocity_latent_input,
        pafno_velocity=pafno_velocity,
        deepwave_velocity_cpu=velocity_zx,
        deepwave_velocity_gpu=velocity_zx.to(device),
        source_amplitudes_cpu=source,
        source_amplitudes_gpu=source.to(device),
        source_locations_cpu=locations,
        source_locations_gpu=locations.to(device),
    )


def build_models(device: torch.device):
    autoencoder = LOLAAutoencoder(
        in_channels=len(SHOT_X),
        latent_channels=LATENT_CHANNELS,
        channels=LATENT_ENCODER_CHANNELS,
        blocks=3,
        bound=5.0,
        saturation="tanh",
    ).to(device).eval()
    velocity_encoder = LOLAVelocityEncoder(
        in_channels=1,
        latent_channels=LATENT_CHANNELS,
        channels=LATENT_ENCODER_CHANNELS,
        blocks=1,
    ).to(device).eval()
    propagator = MultiStepLOLADenoiser(
        history=HISTORY_STEPS,
        latent_channels=LATENT_CHANNELS,
        velocity_channels=LATENT_CHANNELS,
        latent_size=LATENT_SIZE,
        hidden_size=128,
        depth=2,
        heads=8,
        ffn_ratio=2,
    ).to(device).eval()
    pafno = FNO2d(
        SimpleNamespace(model=PAFNOConfig(1 + HISTORY_STEPS, PREDICTION_STEPS))
    ).to(device).eval()
    return autoencoder, velocity_encoder, propagator, pafno


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed_call(function, device: torch.device) -> tuple[torch.Tensor, float]:
    synchronize(device)
    started = perf_counter()
    result = function()
    synchronize(device)
    return result, (perf_counter() - started) * 1000.0


@torch.inference_mode()
def multi_step_sample(
    propagator,
    history,
    velocity_latent,
    physical_time,
    device: torch.device,
    generator,
):
    noisy = torch.randn(
        (history.shape[0], PREDICTION_STEPS, *history.shape[2:]),
        device=device,
        dtype=history.dtype,
        generator=generator,
    )
    diffusion_time = torch.full(
        (history.shape[0],), 0.999, device=device, dtype=torch.float32
    )
    physical_time = torch.full(
        (history.shape[0],), float(physical_time), device=device, dtype=torch.float32
    )
    return propagator(history, noisy, velocity_latent, diffusion_time, physical_time)


@torch.inference_mode()
def run_lola(
    autoencoder,
    velocity_encoder,
    propagator,
    prepared: PreparedCase,
    device: torch.device,
    amp: bool,
    seed: int,
) -> torch.Tensor:
    autocast = torch.autocast(
        device_type=device.type, dtype=torch.bfloat16,
        enabled=amp and device.type == "cuda",
    )
    generator = torch.Generator(device=device).manual_seed(seed)
    with autocast:
        history = autoencoder.encode_trajectory(
            prepared.wave[:, :HISTORY_STEPS], chunk_size=32
        )
        velocity_latent = velocity_encoder(prepared.velocity_latent_input)
        frames = [history[:, index] for index in range(HISTORY_STEPS)]
        while len(frames) < TOTAL_FRAMES:
            latent_history = torch.stack(frames[-HISTORY_STEPS:], dim=1)
            prediction = multi_step_sample(
                propagator,
                latent_history,
                velocity_latent,
                len(frames) - HISTORY_STEPS,
                device,
                generator,
            )
            frames.extend(prediction[:, index] for index in range(PREDICTION_STEPS))
        predicted_latents = torch.stack(
            frames[HISTORY_STEPS:TOTAL_FRAMES], dim=1
        )
        output = autoencoder.decode_trajectory(predicted_latents, chunk_size=32)
    expected = (1, ROLLOUT_STEPS, len(SHOT_X), NX, NZ)
    if tuple(output.shape) != expected:
        raise RuntimeError(f"Unexpected LOLA output: {tuple(output.shape)} != {expected}")
    return output


@torch.inference_mode()
def run_pafno(model, prepared: PreparedCase, device: torch.device) -> torch.Tensor:
    history = torch.zeros(
        (1, NX, NZ, len(SHOT_X), HISTORY_STEPS),
        dtype=prepared.pafno_velocity.dtype,
        device=device,
    )
    predictions = []
    produced = 0
    while produced < ROLLOUT_STEPS:
        prediction = model(torch.cat((prepared.pafno_velocity, history), dim=-1))
        take = min(PREDICTION_STEPS, ROLLOUT_STEPS - produced)
        predictions.append(prediction[..., :take])
        history = torch.cat((history, prediction), dim=-1)[..., -HISTORY_STEPS:]
        produced += take
    return torch.cat(predictions, dim=-1)


@torch.inference_mode()
def run_deepwave(velocity_zx, source_amplitudes, source_locations):
    snapshots: list[torch.Tensor] = []

    def capture(state: deepwave.common.CallbackState) -> None:
        if state.step > 0:
            snapshots.append(state.get_wavefield("wavefield_0").detach().clone())

    result = deepwave.scalar(
        velocity_zx,
        GRID_SPACING,
        INTERNAL_DT,
        source_amplitudes=source_amplitudes,
        source_locations=source_locations,
        accuracy=ACCURACY,
        pml_width=PML_WIDTH,
        pml_freq=SOURCE_FREQUENCY,
        forward_callback=capture,
        callback_frequency=FRAME_INTERVAL_STEPS,
        storage_mode="none",
    )
    snapshots.append(
        result[0][:, PML_WIDTH:-PML_WIDTH, PML_WIDTH:-PML_WIDTH].detach().clone()
    )
    output = torch.stack(snapshots).permute(1, 3, 2, 0).contiguous()
    expected = (int(velocity_zx.shape[0]), NX, NZ, TOTAL_FRAMES)
    if tuple(output.shape) != expected:
        raise RuntimeError(f"Unexpected Deepwave output: {tuple(output.shape)} != {expected}")
    return output


@torch.inference_mode()
def run_deepwave_serial(velocity_zx, source_amplitudes, source_locations):
    """Run one Deepwave solve per source and concatenate the four results."""
    outputs = [
        run_deepwave(
            velocity_zx[index : index + 1],
            source_amplitudes[index : index + 1],
            source_locations[index : index + 1],
        )
        for index in range(int(velocity_zx.shape[0]))
    ]
    output = torch.cat(outputs, dim=0)
    expected = (len(SHOT_X), NX, NZ, TOTAL_FRAMES)
    if tuple(output.shape) != expected:
        raise RuntimeError(
            f"Unexpected serial Deepwave output: {tuple(output.shape)} != {expected}"
        )
    return output


def benchmark_once(method, models, prepared, device, amp, seed):
    autoencoder, velocity_encoder, propagator, pafno = models
    if method == "LOLA latent":
        _, elapsed = timed_call(
            lambda: run_lola(autoencoder, velocity_encoder, propagator, prepared,
                             device, amp, seed),
            device,
        )
        return elapsed
    if method == "PAFNO":
        _, elapsed = timed_call(lambda: run_pafno(pafno, prepared, device), device)
        return elapsed
    if method == "Deepwave GPU":
        _, elapsed = timed_call(
            lambda: run_deepwave_serial(
                prepared.deepwave_velocity_gpu,
                prepared.source_amplitudes_gpu,
                prepared.source_locations_gpu,
            ),
            device,
        )
        return elapsed
    if method == "Deepwave CPU":
        _, elapsed = timed_call(
            lambda: run_deepwave_serial(
                prepared.deepwave_velocity_cpu,
                prepared.source_amplitudes_cpu,
                prepared.source_locations_cpu,
            ),
            torch.device("cpu"),
        )
        return elapsed
    raise ValueError(method)


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = (
        "family", "model", "source_xs", "source_count", "repeat",
        "method", "device", "latency_ms",
    )
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def summarize(rows: list[dict]) -> dict[str, dict[str, float]]:
    summary = {}
    for method in METHODS:
        values = [float(row["latency_ms"]) for row in rows if row["method"] == method]
        mean = statistics.fmean(values)
        summary[method] = {
            "count": len(values),
            "mean_ms": mean,
            "median_ms": statistics.median(values),
            "std_ms": statistics.stdev(values) if len(values) > 1 else 0.0,
            "min_ms": min(values),
            "max_ms": max(values),
            "throughput_models_per_s": 1000.0 / mean,
        }
    baseline = summary["Deepwave CPU"]["mean_ms"]
    for method in METHODS:
        summary[method]["speedup_vs_deepwave_cpu"] = (
            baseline / summary[method]["mean_ms"]
        )
    return summary


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this efficiency benchmark")
    if not args.latent_root.is_dir():
        raise FileNotFoundError(args.latent_root)
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda:0")
    models = build_models(device)
    cases = select_cases(args.model_count)
    print(
        f"models={len(cases)}, grid={NX}x{NZ}, frames={TOTAL_FRAMES}, "
        f"sources={SHOT_X}, latent={LATENT_CHANNELS}x{LATENT_SIZE}x{LATENT_SIZE}, "
        f"amp={not args.no_amp}, gpu={torch.cuda.get_device_name(0)}",
        flush=True,
    )
    rows = []
    for case_index, case in enumerate(cases, start=1):
        prepared = prepare_case(case, device)
        print(f"[{case_index:03d}/{len(cases):03d}] {case.family}/{case.model_name}", flush=True)
        for method in METHODS:
            for _ in range(args.warmup):
                benchmark_once(method, models, prepared, device, not args.no_amp, args.seed)
            for repeat in range(1, args.repeats + 1):
                latency = benchmark_once(
                    method, models, prepared, device, not args.no_amp,
                    args.seed + repeat + case_index,
                )
                rows.append({
                    "family": case.family,
                    "model": case.model_name,
                    "source_xs": ",".join(map(str, case.source_xs)),
                    "source_count": len(case.source_xs),
                    "repeat": repeat,
                    "method": method,
                    "device": "CPU" if method == "Deepwave CPU" else "GPU",
                    "latency_ms": latency,
                })
                print(f"  {method:14s} repeat={repeat}: {latency:9.3f} ms", flush=True)
        del prepared

    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.output_dir / "efficiency_latent_raw.csv"
    write_csv(rows, raw_path)
    report = {
        "metadata": {
            "model_weights": "random_initialization",
            "model_count": len(cases),
            "source_xs": list(SHOT_X),
            "source_count": len(SHOT_X),
            "deepwave_source_mode": "serial_one_scalar_call_per_source",
            "frames": TOTAL_FRAMES,
            "history_frames": HISTORY_STEPS,
            "prediction_frames": ROLLOUT_STEPS,
            "prediction_chunk": PREDICTION_STEPS,
            "latent_channels": LATENT_CHANNELS,
            "latent_spatial_size": [LATENT_SIZE, LATENT_SIZE],
            "latent_encoder_channels": list(LATENT_ENCODER_CHANNELS),
            "propagator_hidden_size": 128,
            "propagator_depth": 2,
            "propagator_heads": 8,
            "propagator_ffn_ratio": 2,
            "amp": not args.no_amp,
            "seed": args.seed,
            "warmup_per_method_per_model": args.warmup,
            "repeats_per_model": args.repeats,
            "cpu_threads": args.cpu_threads,
            "resolution": [NX, NZ],
            "precision": {
                "LOLA latent": "bfloat16 autocast" if not args.no_amp else "float32",
                "PAFNO": "float32",
                "Deepwave": "float32",
            },
            "pafno_input_layout": "(batch, nx, nz, ns, 5)",
            "pafno_output_layout": "(batch, nx, nz, ns, 2)",
        },
        "summary": summarize(rows),
    }
    report["comparison"] = {
        "deepwave_gpu_speedup_vs_cpu": (
            report["summary"]["Deepwave CPU"]["mean_ms"]
            / report["summary"]["Deepwave GPU"]["mean_ms"]
        ),
        "latent_speedup_vs_pafno": (
            report["summary"]["PAFNO"]["mean_ms"]
            / report["summary"]["LOLA latent"]["mean_ms"]
        ),
    }
    report_path = args.output_dir / "efficiency_latent_metrics.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"saved: {raw_path}")
    print(f"saved: {report_path}")
    for method, item in report["summary"].items():
        print(
            f"{method:14s}: mean={item['mean_ms']:.3f} ms, "
            f"speedup={item['speedup_vs_deepwave_cpu']:.3f}x"
        )


if __name__ == "__main__":
    main()
